"""Stage 2: local-LLM extraction of context-dependent PHI (ADR 0002).

The model is asked for **verbatim snippets** plus a type, never for character
offsets — LLMs cannot count characters reliably, but they copy substrings
well. Every occurrence of a returned snippet is located in the source text
(:class:`_Haystack`: case-insensitive, whitespace-tolerant, never inside a
word), which also redacts repeated mentions (coreference) from a single
answer. Output is constrained to a JSON schema via Ollama's ``format``
parameter, so a malformed reply is an error, not a parse gamble. Snippets
that occur nowhere, and malformed items, are counted on
:attr:`LlmExtractor.last_stats` (counts only, no text). A note too long for
one prompt is read in overlapping windows, never cut silently
(:class:`LlmExtractor`). Stage 1's flagged spans are not in the first
prompt: only those the first reply did not cover are asked about, in a
second call.

The stage-2 contract is additive and fail-closed:

- stage 2 **adds** entities stage 1 missed; on overlap, the stage-1
  detection wins (rules are better calibrated where rules apply) — unless
  the stage-2 span strictly contains every stage-1 entity it touches, in
  which case the fuller span supersedes the fragments (redacting more,
  never less);
- an escalation the model **confirms** (an extraction overlaps it) is
  resolved once the merged entities cover every character of it; a partly
  covered one, and one the model stays silent on, **remains escalated** — a local
  model's "no" is not strong enough evidence to unredact anything.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from localscrub.analyzer import Escalation
from localscrub.entities import Entity, EntityType, Stage
from localscrub.llm import GenerationInfo, OllamaClient, OllamaError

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


_TYPES = ", ".join(t.value for t in STAGE2_TYPES)


def _flagged_line(esc: Escalation) -> str:
    return f'- "{esc.text}" (chars {esc.start}-{esc.end}, reason: {esc.reason})'


def extraction_prompt(text: str, escalations: Sequence[Escalation] = ()) -> str:
    """The stage-2 prompt for ``text`` — also the SFT training prompt.

    Fine-tuning trains on this prompt (including stage-1 escalation hints).
    :class:`LlmExtractor` sends it first with no escalations, then again
    with only the flagged spans the first reply did not cover. A long note
    is sent in windows; each window is ``text`` here, with escalation
    offsets relative to it.
    """
    flagged = ""
    if escalations:
        spans = "\n".join(_flagged_line(esc) for esc in escalations)
        flagged = _FLAGGED.format(spans=spans)
    return _PROMPT.format(types=_TYPES, flagged=flagged, document=text)


# --- windows for long notes (ADR 0002, amendment "long notes in windows") ------

#: tokens left free for the model's chat template around the prompt (role
#: markers, an empty think block)
_TEMPLATE_TOKENS = 64
#: the prompt minus the note: instructions, type list and the flagged-span
#: header (counted even when there are no flagged spans)
_PROMPT_OVERHEAD_CHARS = len(
    _PROMPT.format(types=_TYPES, flagged=_FLAGGED.format(spans=""), document="")
)
#: a window is never planned shorter than this, and never split below it
_MIN_WINDOW_CHARS = 200


def _hint_cost(esc: Escalation) -> int:
    """Prompt characters one flagged span adds (its line plus the line break)."""
    return len(_flagged_line(esc)) + 1


def _cut_point(text: str, lo: int, hi: int) -> int:
    """Where a window ending at most at ``hi`` should end; never at or before ``lo``.

    After the last blank line in ``(lo, hi]``, else after the last line
    break, else after the last whitespace, else at ``hi``. A cut after a
    line break never separates CR from LF.
    """
    for seps in (("\n\n", "\r\n\r\n"), ("\n",)):
        ends = [i + len(sep) for sep in seps if (i := text.rfind(sep, lo, hi)) != -1]
        if ends:
            return max(ends)
    for i in range(hi - 1, lo - 1, -1):
        if text[i].isspace():
            return i + 1
    return hi


def _plan_windows(
    text: str,
    start: int,
    end: int,
    budget: int,
    hints: Sequence[Escalation],
    overlap: int,
) -> list[tuple[int, int]]:
    """Cut ``text[start:end]`` into windows that each fit ``budget`` characters.

    A window's cost is its length plus the prompt lines of the flagged spans
    that touch it. Consecutive windows overlap by up to ``overlap``
    characters (the next one starts at a line or word start inside that
    stretch), so an identifier no longer than the overlap that crosses a cut
    is seen whole in the next window. Windows cover every character. A cut
    falls at a paragraph, line or word boundary where one exists in the back
    half of the window, and is moved off a flagged span so the span is seen
    whole in one window.
    """
    windows: list[tuple[int, int]] = []
    s = start
    while True:
        reach = min(s + budget, end)
        cost = sum(_hint_cost(h) for h in hints if h.start < reach and h.end > s)
        limit = s + budget - cost
        if end <= limit:
            windows.append((s, end))
            return windows
        if limit - s < _MIN_WINDOW_CHARS:
            raise OllamaError(
                f"stage 2: flagged spans leave {max(limit - s, 0)} characters of note in a "
                f"{budget}-character window (minimum {_MIN_WINDOW_CHARS})"
            )
        cut = _cut_point(text, s + (limit - s) // 2, limit)
        moved = True
        while moved:  # off any flagged span, unless that would make a tiny window
            moved = False
            for h in hints:
                if h.start < cut < h.end and h.start >= s + (limit - s) // 4:
                    cut, moved = h.start, True
        windows.append((s, cut))
        ov = min(overlap, (cut - s) // 2)
        nxt = cut - ov
        line = text.find("\n", nxt, cut - ov // 2)
        if line != -1:
            nxt = line + 1
        else:  # start at a word start inside the overlap, if there is one
            k = nxt
            while k < cut and not text[k].isspace():
                k += 1
            while k < cut and text[k].isspace():
                k += 1
            if k < cut:
                nxt = k
        s = nxt


def _assign_hints(
    text: str, windows: Sequence[tuple[int, int]], hints: Sequence[Escalation]
) -> list[tuple[Escalation, ...]]:
    """The flagged spans each window's prompt lists, in full-text offsets.

    A span goes to every window that contains it whole. A span no window
    contains whole (longer than a window can hold) goes, clipped, to each
    window it touches, so no flagged span is left out of every prompt.
    """
    contained = [[h for h in hints if s <= h.start and h.end <= e] for s, e in windows]
    whole = {id(h) for group in contained for h in group}
    result: list[tuple[Escalation, ...]] = []
    for (s, e), group in zip(windows, contained, strict=True):
        inside = {id(h) for h in group}
        chosen: list[Escalation] = []
        for h in hints:
            if id(h) in inside:
                chosen.append(h)
            elif id(h) not in whole and h.start < e and h.end > s:
                a, b = max(h.start, s), min(h.end, e)
                chosen.append(replace(h, start=a, end=b, text=text[a:b]))
        result.append(tuple(chosen))
    return result


def _shifted(hints: Sequence[Escalation], offset: int) -> tuple[Escalation, ...]:
    """``hints`` with offsets relative to a window starting at ``offset``."""
    if offset == 0:
        return tuple(hints)
    return tuple(replace(h, start=h.start - offset, end=h.end - offset) for h in hints)


def _parse_reply(reply: str) -> list[object]:
    """The reply's ``entities`` list; salvage complete items if truncated.

    ``num_predict`` bounds runaway decoding, so a very long extraction list
    can arrive cut mid-object. A reply the server reports as cut never gets
    here (its window is read again in smaller windows); this salvage is for
    a backend that does not report it. Every complete item is still usable —
    each is independently verified against the source text — so parse the
    longest well-formed prefix rather than discarding the note. A reply with
    no parseable prefix is still an error.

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


def _accepted(candidates: Sequence[Entity], text: str) -> tuple[Entity, ...]:
    """``candidates`` as non-overlapping spans of ``text``, sorted by start.

    A span inside a longer one is dropped ("Alma Quimby" over "Quimby").
    Spans that overlap only in part merge into their union, typed by the
    longest of them: no character that any candidate covered is left out,
    so a second pass can only add to the first.
    """
    merged: list[tuple[int, int, Entity]] = []  # start, end, longest member
    for candidate in sorted(candidates, key=lambda e: (e.start, -e.end)):
        if merged and candidate.start < merged[-1][1]:
            start, end, longest = merged[-1]
            if candidate.end - candidate.start > longest.end - longest.start:
                longest = candidate
            merged[-1] = (start, max(end, candidate.end), longest)
        else:
            merged.append((candidate.start, candidate.end, candidate))
    return tuple(
        longest
        if (longest.start, longest.end) == (start, end)
        else replace(longest, start=start, end=end, text=text[start:end])
        for start, end, longest in merged
    )


@dataclass(frozen=True)
class ExtractionStats:
    """Counts from one :meth:`LlmExtractor.extract` call; never any text.

    Item counts are summed over all windows of both passes. ``unmatched``
    items had a valid type and snippet that occurs nowhere in the note (the
    model paraphrased or normalized it), so nothing was redacted for them.
    ``invalid`` items were not objects, had an unknown or disallowed type,
    or a non-string or blank ``text``. ``windows`` is how many windows the
    first pass read the note in (1 for a note that fits one prompt);
    ``calls`` is how many model calls both passes took, including calls
    whose reply was cut or whose prompt overflowed and were redone as
    smaller windows. ``flagged`` is how many stage-1 flagged spans were
    passed in; ``rechecked`` is how many of them the first pass did not
    cover, so the second pass asked about them.
    """

    items: int
    located: int
    unmatched: int
    invalid: int
    windows: int = 1
    calls: int = 1
    flagged: int = 0
    rechecked: int = 0


class LlmExtractor:
    """Extracts context-dependent PHI with a local LLM backend.

    A note that does not fit one prompt is read in overlapping windows, one
    model call each (ADR 0002, amendment "long notes in windows"). With no
    tokenizer for the served model, the window size is a character budget:

        tokens  = num_ctx - num_predict - 64 - ceil(prompt overhead chars / chars_per_token)
        chars   = floor(tokens * chars_per_token)

    The reply keeps its full ``num_predict`` reserve, so a prompt that fits
    leaves room for the longest reply and Ollama never has to cut or shift
    the context. ``chars_per_token`` is pessimistic on purpose: English
    clinical prose runs near 4 characters per token, dense IDs, numbers and
    non-Latin text nearer 1-2. With the defaults (num_ctx 8192, num_predict
    4096, 2.0 characters per token; the prompt overhead is 1,571 characters)
    a window holds 6,492 characters, so a note up to that length is one call
    with the prompt :func:`extraction_prompt` builds for it.

    Stage 1's flagged spans are not in that first pass: with them in the
    prompt, a model tends to confirm the flagged span and stop listing
    other names (ADR 0002, amendment "flagged spans in a second call"). A
    flagged span counts as covered when a span located from the first pass
    overlaps it (:func:`~localscrub.analyzer.apply_stage2` resolves the
    escalation only if the merged entities cover all of it; a partly
    covered one stays escalated). The spans left uncovered are listed in a
    second pass, which reads only the windows that hold one; their prompt
    lines count against the window budget, and no cut falls inside one.
    The result is the union of both passes.

    When the server reports that a reply stopped at the token limit, or that
    the prompt took more tokens than the reply reserve leaves (see
    :class:`~localscrub.llm.GenerationInfo`), that window is read again in
    smaller windows, up to ``max_splits`` times; after that, ``extract``
    raises :class:`OllamaError` (numbers only): a visible failure, never a
    silent partial pass. A backend that reports nothing is trusted to the
    character budget, and a cut reply from it is salvaged item by item.
    """

    def __init__(
        self,
        client: OllamaClient | None = None,
        *,
        confidence: float = 0.85,
        seed: int = 0,
        num_ctx: int = 8192,
        chars_per_token: float = 2.0,
        overlap_chars: int = 400,
        max_splits: int = 2,
    ) -> None:
        if chars_per_token <= 0:
            raise ValueError(f"chars_per_token must be positive, got {chars_per_token}")
        if overlap_chars < 0 or max_splits < 0:
            raise ValueError("overlap_chars and max_splits must not be negative")
        self.client = client if client is not None else OllamaClient()
        self.confidence = confidence
        self.seed = seed
        # Ollama defaults to a 4096-token window and cuts a longer prompt
        # without an error; the window plan keeps every prompt inside num_ctx.
        self.num_ctx = num_ctx
        # Bounds runaway schema-constrained decoding (it can loop until the
        # request timeout), and is the reply reserve in the window budget.
        self.num_predict = 4096
        self.chars_per_token = chars_per_token
        self.overlap_chars = overlap_chars
        self.max_splits = max_splits
        #: counts from the last successful :meth:`extract` call (None before
        #: the first one, and while a call is running or after it failed)
        self.last_stats: ExtractionStats | None = None

    @property
    def window_chars(self) -> int:
        """Characters of note plus flagged-span lines that one prompt may hold."""
        overhead = math.ceil(_PROMPT_OVERHEAD_CHARS / self.chars_per_token)
        tokens = self.num_ctx - self.num_predict - _TEMPLATE_TOKENS - overhead
        return max(0, math.floor(tokens * self.chars_per_token))

    def extract(self, text: str, escalations: Sequence[Escalation] = ()) -> tuple[Entity, ...]:
        """All LLM-found identifier spans in ``text``, sorted, non-overlapping.

        The note is read once with no flagged spans in the prompt, then once
        more, only where needed, with the flagged spans that pass did not
        cover (see the class docstring). Items the model returned but that
        produced no span are counted on :attr:`last_stats`. Every snippet,
        from any window of either pass, is searched in the whole note, so a
        name found in one window is also redacted where it recurs in the
        others, as with a single call.
        """
        self.last_stats = None
        budget = self.window_chars
        if budget < _MIN_WINDOW_CHARS:
            raise OllamaError(
                f"stage 2: num_ctx {self.num_ctx} leaves {budget} characters per window after "
                f"the {self.num_predict}-token reply reserve (minimum {_MIN_WINDOW_CHARS}); "
                "raise num_ctx"
            )
        flagged = tuple(escalations)
        replies: list[list[object]] = []  # parsed items, one list per window read
        calls = [0]
        self._read_note(text, budget, (), replies, calls)
        windows = len(replies)
        haystack = _Haystack(text)
        found: dict[str, list[tuple[int, int]] | None] = {}
        items = [item for window_items in replies for item in window_items]
        candidates, counts = self._locate(haystack, items, found)

        # Covered: any overlap. apply_stage2 also needs full coverage to resolve
        # the escalation, so a partly covered span stays escalated (fail-closed).
        first = _accepted(candidates, text)
        uncovered = tuple(
            h for h in flagged if not any(e.start < h.end and h.start < e.end for e in first)
        )
        if uncovered:
            replies = []
            self._read_note(text, budget, uncovered, replies, calls)
            items = [item for window_items in replies for item in window_items]
            more, more_counts = self._locate(haystack, items, found)
            candidates.extend(more)
            counts = [a + b for a, b in zip(counts, more_counts, strict=True)]
        self.last_stats = ExtractionStats(
            *counts,
            windows=windows,
            calls=calls[0],
            flagged=len(flagged),
            rechecked=len(uncovered),
        )
        return _accepted(candidates, text)

    def _read_note(
        self,
        text: str,
        budget: int,
        hints: Sequence[Escalation],
        replies: list[list[object]],
        calls: list[int],
    ) -> None:
        """Read ``text`` in windows of ``budget`` characters, listing ``hints`` in their prompts.

        With hints (the second pass), a window that holds none is not read.
        """
        windows = _plan_windows(text, 0, len(text), budget, hints, self.overlap_chars)
        for (start, end), window_hints in zip(
            windows, _assign_hints(text, windows, hints), strict=True
        ):
            if hints and not window_hints:
                continue
            self._read_window(text, start, end, window_hints, 0, replies, calls)

    def _locate(
        self,
        haystack: _Haystack,
        items: Sequence[object],
        found: dict[str, list[tuple[int, int]] | None],
    ) -> tuple[list[Entity], list[int]]:
        """Every span the ``items`` locate in the note, and the four item counts.

        The counts are ``[items, located, unmatched, invalid]``, as on
        :class:`ExtractionStats`. ``found`` caches one search per distinct
        snippet across both passes.
        """
        text = haystack.text
        candidates: list[Entity] = []
        located = unmatched = invalid = 0
        for item in items:
            entity_type = self._valid_type(item)
            snippet = item.get("text") if isinstance(item, dict) else None
            spans = None
            if entity_type is not None and isinstance(snippet, str):
                if snippet not in found:
                    found[snippet] = haystack.locate(snippet)
                spans = found[snippet]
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
        return candidates, [len(items), located, unmatched, invalid]

    def _read_window(
        self,
        text: str,
        start: int,
        end: int,
        hints: Sequence[Escalation],
        depth: int,
        replies: list[list[object]],
        calls: list[int],
    ) -> None:
        """Run the model on ``text[start:end]``; redo it in smaller windows if it did not fit."""
        calls[0] += 1
        reply = self.client.generate(
            extraction_prompt(text[start:end], _shifted(hints, start)),
            schema=_SCHEMA,
            seed=self.seed,
            temperature=0.0,
            num_ctx=self.num_ctx,
            num_predict=self.num_predict,
        )
        problem = self._overflow(getattr(self.client, "last_info", None))
        if problem is None:
            replies.append(_parse_reply(reply))
            return
        size = end - start
        if depth >= self.max_splits or size < 2 * _MIN_WINDOW_CHARS:
            raise OllamaError(
                f"stage 2: {problem} on a {size}-character window after {depth} "
                f"split{'' if depth == 1 else 's'} (max_splits {self.max_splits}); "
                "stage 2 cannot cover this note"
            )
        overlap = min(self.overlap_chars, size // 4)
        budget = (size + sum(_hint_cost(h) for h in hints) + 1) // 2 + overlap
        windows = _plan_windows(text, start, end, budget, hints, overlap)
        for (s, e), window_hints in zip(windows, _assign_hints(text, windows, hints), strict=True):
            if hints and not window_hints:
                continue  # second pass: nothing to ask in this part
            self._read_window(text, s, e, window_hints, depth + 1, replies, calls)

    def _overflow(self, info: object) -> str | None:
        """Why the server's report says the last window did not fit (numbers only), or None."""
        if not isinstance(info, GenerationInfo):
            return None  # a backend that reports nothing: trust the character budget
        if info.done_reason == "length":
            return (
                f"the reply stopped at the token limit (num_predict {self.num_predict}, "
                f"num_ctx {self.num_ctx})"
            )
        room = self.num_ctx - self.num_predict
        if info.prompt_eval_count is not None and info.prompt_eval_count > room:
            return (
                f"the prompt took {info.prompt_eval_count} tokens, more than the {room} left "
                f"beside the reply reserve (num_ctx {self.num_ctx}, num_predict "
                f"{self.num_predict})"
            )
        return None

    @staticmethod
    def _valid_type(item: object) -> EntityType | None:
        if not isinstance(item, dict):
            return None
        try:
            entity_type = EntityType(item.get("type"))
        except (ValueError, TypeError):  # TypeError: an unhashable "type"
            return None
        return entity_type if entity_type in STAGE2_TYPES else None
