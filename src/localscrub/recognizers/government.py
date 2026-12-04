"""US Social Security number recognizer."""

from __future__ import annotations

import bisect
import re
from typing import ClassVar

from localscrub.entities import Entity, EntityType
from localscrub.recognizers.base import Pattern, RegexRecognizer


class SsnRecognizer(RegexRecognizer):
    """SSNs with SSA structural rules (no 000/666/9xx area, 00 group, 0000 serial).

    A separated ``123-45-6789`` is strong on its own (0.85); the rarer dotted
    ``123.45.6789`` is escalated (0.70) unless a context word lifts it. A bare 9-digit run
    is noise-floor (0.30) — reportable only when a context word like ``SSN``
    nearby boosts it into the escalation band, where stage 2 (or a human)
    adjudicates.

    A value *directly* labeled as an SSN (``SSN: 666-12-3456``) is different:
    the label is the evidence, as with ``MRN:``. It is accepted in any
    separator style and without the structural rules — a mistyped or
    placeholder-range number under an SSN label is still something the author
    called an SSN, and leaving it in the text is the unsafe direction.
    """

    name: ClassVar[str] = "ssn"
    entity_type: ClassVar[EntityType] = EntityType.SSN
    patterns: ClassVar[tuple[Pattern, ...]] = (
        Pattern(
            re.compile(
                r"\b(?P<label>SSN|SS#|social security (?:number|no\.?|#))\s*(?:is\s*)?[:#]?\s*"
                r"(?P<ssn>\d{3}[-. ]?\d{2}[-. ]?\d{4})(?!\d|[-.]\d)",
                re.IGNORECASE,
            ),
            confidence=0.95,
            group="ssn",
        ),
        Pattern(
            re.compile(
                r"(?<![\d-])(?P<area>\d{3})[- ](?P<grp>\d{2})[- ](?P<serial>\d{4})(?![\d-])"
            ),
            confidence=0.85,
        ),
        # 123.45.6789: a rarer style, so escalated unless "SSN" is nearby
        Pattern(
            re.compile(
                r"(?<![\d.-])(?P<area>\d{3})\.(?P<grp>\d{2})\.(?P<serial>\d{4})(?!\d|[-.]\d)"
            ),
            confidence=0.70,
        ),
        Pattern(
            re.compile(r"(?<![\d-])(?P<area>\d{3})(?P<grp>\d{2})(?P<serial>\d{4})(?![\d-])"),
            confidence=0.30,
        ),
    )
    context_words: ClassVar[frozenset[str]] = frozenset({"ssn", "social security"})

    def analyze(self, text: str) -> list[Entity]:
        """Drop the unlabeled match of a value the labeled pattern already took."""
        # kept never overlaps itself, so sorted by start only the neighbours of
        # an entity's insertion point can overlap it
        kept: list[Entity] = []
        starts: list[int] = []
        for entity in sorted(super().analyze(text), key=lambda e: -e.confidence):
            i = bisect.bisect_left(starts, entity.start)
            if i < len(kept) and kept[i].start < entity.end:
                continue
            if i > 0 and kept[i - 1].end > entity.start:
                continue
            starts.insert(i, entity.start)
            kept.insert(i, entity)
        return kept

    def validate(self, match: re.Match[str]) -> float | None:
        if "label" in match.re.groupindex:
            return 0.0
        area = match.group("area")
        if area == "000" or area == "666" or area.startswith("9"):
            return None
        if match.group("grp") == "00" or match.group("serial") == "0000":
            return None
        return 0.0
