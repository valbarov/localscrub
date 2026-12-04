"""Stage 2: local-LLM extraction of context-dependent PHI (ADR 0002).

The model is asked for **verbatim snippets** plus a type, never for character
offsets — LLMs cannot count characters reliably, but they copy substrings
well. Every occurrence of a returned snippet is located in the source text
(:class:`_Haystack`: case-insensitive, whitespace-tolerant, never inside a
word), which also redacts repeated mentions (coreference) from a single
answer. Output is constrained to a JSON schema via Ollama's ``format``
parameter, so a malformed reply is an error, not a parse gamble. Snippets
that occur nowhere, and malformed items, are counted on
:attr:`LlmExtractor.last_stats` (counts only, no text).

The stage-2 contract is additive and fail-closed:

- stage 2 **adds** entities stage 1 missed; on overlap, the stage-1
  detection wins (rules are better calibrated where rules apply) — unless
  the stage-2 span strictly contains every stage-1 entity it touches, in
  which case the fuller span supersedes the fragments (redacting more,
  never less);
- an escalation the model **confirms** (any extraction overlapping it) is
  resolved; one the model stays silent on **remains escalated** — a local
  model's "no" is not strong enough evidence to unredact anything.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from localscrub.analyzer import Escalation
from localscrub.entities import Entity, EntityType, Stage
from localscrub.llm import OllamaClient, OllamaError

#: everything text-representable; FULL_FACE_PHOTO cannot occur in text
STAGE2_TYPES: tuple[EntityType, ...] = tuple(
    t for t in EntityType if t is not EntityType.FULL_FACE_PHOTO
)

_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": [t.value for t in STAGE2_TYPES]},
                    "text": {"type": "string"},
                },
                "required": ["type", "text"],
            },
        }
    },
    "required": ["entities"],
}

_PROMPT = """\
You are stage 2 of a PHI/PII de-identification pipeline for clinical and
free-form text. Stage 1 (rules) already caught well-formatted identifiers;
your job is everything context-dependent:

- person names, including relatives, providers, and household members (NAME)
- names of employers, organizations, and healthcare facilities — a clinic
  name in a letterhead counts (NAME)
- addresses and other geographic subdivisions smaller than a state (GEO_SUBDIVISION)
- narrative date elements smaller than a year: months, days, seasons,
  holidays tied to the person ("passed away in January") — a bare year is
  NOT an identifier (DATE)
- occupations, life events, and other details specific enough to identify
  someone ("retired from the fire department") (OTHER_UNIQUE_ID)
- unusual identifier formats stage 1's rules would not recognize

List every identifier in the document below. For each, return its type and
the EXACT verbatim substring as it appears in the document — copy it
character for character, do not normalize, expand, or trim it. If the same
identifier appears several times, one entry is enough. Return an empty list
if there is nothing.

Types: {types}
{flagged}
Document:
{document}
"""

_FLAGGED = """
Stage 1 flagged these uncertain spans. For each one that is an identifier,
include it in your output with the correct type; if it is not an
identifier, simply leave it out:
{spans}
"""


def extraction_prompt(text: str, escalations: Sequence[Escalation] = ()) -> str:
    """The stage-2 prompt for ``text`` — also the SFT training prompt.

    Fine-tuning trains on exactly what inference sends (including stage-1
    escalation hints), so the tuned model never sees a distribution shift.
    """
    flagged = ""
    if escalations:
        spans = "\n".join(
            f'- "{esc.text}" (chars {esc.start}-{esc.end}, reason: {esc.reason})'
            for esc in escalations
        )
        flagged = _FLAGGED.format(spans=spans)
    types = ", ".join(t.value for t in STAGE2_TYPES)
    return _PROMPT.format(types=types, flagged=flagged, document=text)


def _parse_reply(reply: str) -> list[object]:
    """The reply's ``entities`` list; salvage complete items if truncated.

    ``num_predict`` bounds runaway decoding, so a very long extraction list
    can arrive cut mid-object. Every complete item is still usable — each is
    independently verified against the source text — so parse the longest
    well-formed prefix rather than discarding the note. A reply with no
    parseable prefix is still an error.

    The reply quotes the note, so error messages state only the failure
    kind, the reply length, and the JSON error position; the raw reply
    rides on ``OllamaError.reply`` (sensitive, never in the message).
    """
    try:
        data = json.loads(reply)
    except json.JSONDecodeError as exc:
        closers = [m.end() for m in re.finditer(r"\}", reply)]
        for end in reversed(closers[-64:]):
            try:
                data = json.loads(reply[:end] + "]}")
            except ValueError:
                continue
            break
        else:
            # from None: a chained JSONDecodeError would carry the reply in .doc
            raise OllamaError(
                f"stage-2 reply is not schema-shaped: {exc.msg} (char {exc.pos} of "
                f"{len(reply)}), no parseable prefix",
                reply=reply,
            ) from None
    if not isinstance(data, dict) or "entities" not in data:
        # never name the keys: the model may have put note text in them
        shape = f"{len(data)} keys" if isinstance(data, dict) else f"JSON {type(data).__name__}"
        raise OllamaError(
            f"stage-2 reply has no entity list: {shape}, {len(reply)} chars", reply=reply
        )
    items = data["entities"]
    if not isinstance(items, list):
        raise OllamaError(
            f"stage-2 reply has no entity list: 'entities' is JSON {type(items).__name__}, "
            f"{len(reply)} chars",
            reply=reply,
        )
    return items


#: punctuation a model may add around a snippet ("Quimby." at a sentence end)
_EDGE_PUNCT = ".,;:!?\"'`()[]{}<>“”‘’«»"
#: snippets shorter than this match case-sensitively ("Al" must not hit "AL"
#: or "et al"); at 3+ characters a case variant is far more likely the same value
_MIN_FOLD_LEN = 3
_LETTER = re.compile(r"[^\W\d_]")
_DIGIT = re.compile(r"\d")


def _edge_guard(char: str, *, before: bool) -> str:
    """Lookaround that keeps a match from starting/ending inside a word.

    A letter may not touch a letter and a digit may not touch a digit, so
    "May" skips "Maybe" and "12" skips "123", but "1234" still matches in
    "MRN1234". A punctuation edge has no guard.
    """
    if _LETTER.match(char):
        cls = r"[^\W\d_]"
    elif _DIGIT.match(char):
        cls = r"\d"
    else:
        return ""
    return f"(?<!{cls})" if before else f"(?!{cls})"


def _first_letter(s: str) -> str:
    return next((c for c in s if c.isalpha()), "")


class _Haystack:
    """The note text, ready for tolerant snippet search.

    Case-insensitive search runs on ``text.casefold()``. Folding can make a
    character longer ("ß" -> "ss"), so a map from folded positions back to
    original ones keeps every offset exact; a match that ends inside an
    expanded character takes the whole character (redact more, not less).
    """

    def __init__(self, text: str) -> None:
        self.text = text
        folded = text.casefold()
        # folding never shortens a character, so equal length means 1:1
        self._origin: list[int] | None = None
        if len(folded) != len(text):
            origin: list[int] = []
            for i, char in enumerate(text):
                origin.extend([i] * len(char.casefold()))
            self._origin = origin
        self.folded = folded

    def locate(self, snippet: str) -> list[tuple[int, int]] | None:
        """``(start, end)`` of every occurrence of ``snippet``; None if it is blank.

        - Case-insensitive (full Unicode case folding), except that a snippet
          starting with a capital letter needs a capital there too ("May" does
          not match the verb "may"), and snippets under ``_MIN_FOLD_LEN``
          characters match case-sensitively.
        - Any whitespace run in the snippet matches any whitespace run in the
          text (newlines, CRLF, tabs, U+00A0).
        - A match never starts or ends inside a word (:func:`_edge_guard`).
        - Punctuation at the snippet's ends is optional: the snippet is also
          searched with it trimmed, and both sets of matches are returned.
        """
        stripped = snippet.strip()
        core = stripped
        while core and (core[0] in _EDGE_PUNCT or core[-1] in _EDGE_PUNCT):
            core = core.strip(_EDGE_PUNCT).strip()
        if not core:
            return None
        fold = len(core) >= _MIN_FOLD_LEN
        spans: list[tuple[int, int]] = []
        for form in dict.fromkeys((core, stripped)):
            tokens = (form.casefold() if fold else form).split()
            pattern = re.compile(
                _edge_guard(form[0], before=True)
                + r"\s+".join(map(re.escape, tokens))
                + _edge_guard(form[-1], before=False)
            )
            capital = _first_letter(form).isupper()
            for m in pattern.finditer(self.folded if fold else self.text):
                start, end = self._span(*m.span()) if fold else m.span()
                if capital and _first_letter(self.text[start:end]).islower():
                    continue
                spans.append((start, end))
        return spans

    def _span(self, start: int, end: int) -> tuple[int, int]:
        if self._origin is None:
            return start, end
        return self._origin[start], self._origin[end - 1] + 1


@dataclass(frozen=True)
class ExtractionStats:
    """Counts from one :meth:`LlmExtractor.extract` call; never any text.

    ``unmatched`` items had a valid type and snippet that occurs nowhere in
    the note (the model paraphrased or normalized it), so nothing was
    redacted for them. ``invalid`` items were not objects, had an unknown or
    disallowed type, or a non-string or blank ``text``.
    """

    items: int
    located: int
    unmatched: int
    invalid: int


class LlmExtractor:
    """Extracts context-dependent PHI with a local LLM backend."""

    def __init__(
        self,
        client: OllamaClient | None = None,
        *,
        confidence: float = 0.85,
        seed: int = 0,
        num_ctx: int = 8192,
    ) -> None:
        self.client = client if client is not None else OllamaClient()
        self.confidence = confidence
        self.seed = seed
        # Ollama defaults to a 4096-token window; long documents (e.g. the
        # MTSamples benchmark) would be silently truncated at that size.
        self.num_ctx = num_ctx
        # Bounds runaway schema-constrained decoding (it can loop until the
        # request timeout). Truncated replies are salvaged item by item.
        self.num_predict = 4096
        #: counts from the last successful :meth:`extract` call (None before
        #: the first one, and while a call is running or after it failed)
        self.last_stats: ExtractionStats | None = None

    def extract(self, text: str, escalations: Sequence[Escalation] = ()) -> tuple[Entity, ...]:
        """All LLM-found identifier spans in ``text``, sorted, non-overlapping.

        Items the model returned but that produced no span are counted on
        :attr:`last_stats`.
        """
        self.last_stats = None
        reply = self.client.generate(
            extraction_prompt(text, escalations),
            schema=_SCHEMA,
            seed=self.seed,
            temperature=0.0,
            num_ctx=self.num_ctx,
            num_predict=self.num_predict,
        )
        items = _parse_reply(reply)

        haystack = _Haystack(text)
        candidates: list[Entity] = []
        located = unmatched = invalid = 0
        for item in items:
            entity_type = self._valid_type(item)
            snippet = item.get("text") if isinstance(item, dict) else None
            spans = (
                haystack.locate(snippet)
                if entity_type is not None and isinstance(snippet, str)
                else None
            )
            if entity_type is None or spans is None:
                invalid += 1
                continue
            if not spans:
                unmatched += 1
                continue
            located += 1
            candidates.extend(
                Entity(
                    type=entity_type,
                    start=start,
                    end=end,
                    text=text[start:end],
                    confidence=self.confidence,
                    stage=Stage.LLM,
                )
                for start, end in spans
            )
        self.last_stats = ExtractionStats(len(items), located, unmatched, invalid)

        # Longer snippet wins overlaps ("Alma Quimby" over "Quimby").
        candidates.sort(key=lambda e: (e.start - e.end, e.start))
        accepted: list[Entity] = []
        for candidate in candidates:
            if not any(candidate.start < a.end and a.start < candidate.end for a in accepted):
                accepted.append(candidate)
        accepted.sort(key=lambda e: e.start)
        return tuple(accepted)

    @staticmethod
    def _valid_type(item: object) -> EntityType | None:
        if not isinstance(item, dict):
            return None
        try:
            entity_type = EntityType(item.get("type"))
        except (ValueError, TypeError):  # TypeError: an unhashable "type"
            return None
        return entity_type if entity_type in STAGE2_TYPES else None
