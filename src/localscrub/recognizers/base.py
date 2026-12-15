"""Recognizer framework for stage 1 (rules).

Confidence calibration contract
-------------------------------
Recognizers assign confidence on a shared scale so the analyzer's thresholds
mean the same thing across entity types:

- ``0.95-1.0``  structurally near-unambiguous or checksum/label-validated
  (an email address; a Luhn-valid card number; ``MRN: 4859302``)
- ``0.80-0.94`` strong format, validated (dashed SSN passing area rules;
  ISO date; parseable IP address; scheme-full URL)
- ``0.40-0.79`` plausible format that needs context (bare NANP phone number;
  ambiguous numeric date) — the escalation band
- ``< 0.40``    noise floor (a bare 9-digit run with no context); dropped by
  the analyzer unless a context word boosts it into the band above

Context words found near a match add ``context_boost`` to its confidence,
capped at 1.0. A recognizer's ``validate`` hook can adjust confidence further
or reject the match outright.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar, Protocol, cast, runtime_checkable

from localscrub.entities import Entity, EntityType, Stage

#: What may stand between an ID label and its value, after any spaces: a
#: number sign, a colon and a number sign right before the value, each
#: optional (``MRN #: 123``, ``MRN: #123``, ``MRN#123``). The number sign
#: stays outside the value. Each optional part starts with a literal, so a
#: run of spaces is read once.
ID_SEPARATOR = r"(?:#\s*)?(?::\s*)?(?:#\s*)?"

#: The word that turns a noun into an ID label (``record number``, ``plan ID``,
#: ``policy #``).
ID_WORD = r"(?:identifier|number|num\.?|no\.?|id|#)"

#: Space between the words of one ID label (``record number``, ``visit ID``,
#: ``health plan``): spaces and tabs, never a line break. A label sits on one
#: line: a word that ends a line and a word that starts the next (``Order``,
#: then ``Code: E0601``) are two things, not one label. The value may still
#: stand on the line after its label; that gap belongs to the separator.
LABEL_GAP = r"[^\S\r\n]*"
#: The same, where the label words must be apart (``provider ID``).
LABEL_SPACE = r"[^\S\r\n]+"


@runtime_checkable
class Recognizer(Protocol):
    """Anything that can find entities in text."""

    name: str

    def analyze(self, text: str) -> list[Entity]: ...


@dataclass(frozen=True, slots=True)
class Pattern:
    """One regex a recognizer matches, with its base confidence.

    ``group`` selects which regex group becomes the entity span — useful for
    labeled identifiers where the label (``MRN:``) is evidence but only the
    value should be redacted.
    """

    regex: re.Pattern[str]
    confidence: float
    group: int | str = 0


class RegexRecognizer:
    """Config-driven recognizer: patterns + optional validation + context boost.

    Subclasses set the class attributes and may override ``validate`` (checksum
    or range checks; return a confidence delta, or ``None`` to reject the
    match) and ``entity_type_for`` (per-match type choice, e.g. FAX vs PHONE).
    """

    name: ClassVar[str]
    entity_type: ClassVar[EntityType]
    patterns: ClassVar[tuple[Pattern, ...]]
    context_words: ClassVar[frozenset[str]] = frozenset()
    context_boost: ClassVar[float] = 0.2
    window_before: ClassVar[int] = 40
    window_after: ClassVar[int] = 10
    #: For labeled values whose pattern requires a digit with a lookahead
    #: like ``(?=[A-Za-z-]*\d)``: the class that lookahead scans (``"A-Za-z-"``).
    #: Set it so a long run of that class with no digit after it stays linear
    #: (see ``_matches``).
    value_lead: ClassVar[str | None] = None

    def analyze(self, text: str) -> list[Entity]:
        entities: list[Entity] = []
        for pattern in self.patterns:
            for match in self._matches(pattern, text):
                delta = self.validate(match)
                if delta is None:
                    continue
                start, end = match.span(pattern.group)
                window = self._window(text, start, end)
                confidence = pattern.confidence + delta
                if self.context_words and any(w in window for w in self.context_words):
                    confidence += self.context_boost
                confidence = min(max(confidence, 0.0), 1.0)
                entities.append(
                    Entity(
                        type=self.entity_type_for(match, window),
                        start=start,
                        end=end,
                        text=text[start:end],
                        confidence=confidence,
                        stage=Stage.RULES,
                    )
                )
        return entities

    def _matches(self, pattern: Pattern, text: str) -> Iterator[re.Match[str]]:
        """The matches ``pattern.regex.finditer(text)`` gives, in linear time.

        With ``value_lead`` set, the digit lookahead reads to the end of a run
        of ``value_lead`` characters, so in a long run with no digit after it
        and a label every few characters (``MRN-MRN-MRN-...``) every label
        would read the rest of the run: quadratic time. No match can use the
        middle of such a run: a label and its separators read at most about
        20 run characters in a row, so a label there leaves its value inside
        the run, where the lookahead fails. The scan therefore runs over a
        copy with the letters there (beyond ``_LABEL_REACH`` from both ends)
        replaced by ``x``: character classes, word boundaries and run ends are
        unchanged, but the label words are gone. Each match found there is
        matched again on the real text.
        """
        if self.value_lead is None:
            return pattern.regex.finditer(text)
        masked = _mask_dead_runs(text, self.value_lead, pattern.regex.flags)
        if masked is text:
            return pattern.regex.finditer(text)
        return (
            cast(re.Match[str], pattern.regex.match(text, m.start()))
            for m in pattern.regex.finditer(masked)
        )

    def validate(self, match: re.Match[str]) -> float | None:
        """Return a confidence delta for the match, or ``None`` to reject it."""
        return 0.0

    def entity_type_for(self, match: re.Match[str], window: str) -> EntityType:
        """Choose the entity type for a match; ``window`` is lowercased context."""
        return self.entity_type

    def _window(self, text: str, start: int, end: int) -> str:
        lo = max(0, start - self.window_before)
        hi = min(len(text), end + self.window_after)
        return text[lo:hi].lower()


#: How many characters of a run of ``value_lead`` characters a label and its
#: separators may read in a row. The longest is
#: ``healthinsurancecoverageidentifieris`` (35 letters: the gaps may match
#: nothing); this leaves a margin for new labels.
_LABEL_REACH = 64


@functools.cache
def _dead_run_regexes(lead: str, flags: int) -> tuple[re.Pattern[str], re.Pattern[str]]:
    # a whole run (it starts where no run character precedes it) of more than
    # twice the reach, with no digit after it; same flags as the pattern, so
    # the classes (and \d) match exactly what the lookahead matches
    run = re.compile(rf"(?<![{lead}])[{lead}]{{{2 * _LABEL_REACH + 1},}}+(?!\d)", flags)
    letter = re.compile(r"[A-Za-z]", flags)
    return run, letter


def _mask_dead_runs(text: str, lead: str, flags: int) -> str:
    """``text`` with the letters in the middle of long digit-free runs set to ``x``.

    Returns ``text`` itself when there is no such run.
    """
    run, letter = _dead_run_regexes(lead, flags)
    pieces: list[str] = []
    pos = 0
    for match in run.finditer(text):
        lo, hi = match.start() + _LABEL_REACH, match.end() - _LABEL_REACH
        pieces.append(text[pos:lo])
        pieces.append(letter.sub("x", text[lo:hi]))
        pos = hi
    if not pieces:
        return text
    pieces.append(text[pos:])
    return "".join(pieces)
