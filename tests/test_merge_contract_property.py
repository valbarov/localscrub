"""Property tests: stage 2 can add redactions, never remove or shrink one.

ADR 0002 makes the stage-2 merge additive and fail-closed. These tests check
it for generated notes, generated earlier-tier results (stage 1, NER and
escalations) and generated stage-2 output, including the output of a model
that failed or was hijacked by text in the note: silence, garbage, snippets
that occur nowhere, case and whitespace variants, duplicates, every type,
spans that overlap, contain or sit inside earlier spans, and the whole note.

The redacted set is read from the output, not taken on trust: ``redacted``
must be exactly the note with each entity span (checked non-overlapping)
replaced by its placeholder, so the characters the output hides are the
union of the entity spans.

What stage 2 may change; none of it moves a character in or out of the
redacted set (``test_what_stage2_may_change_never_moves_the_redacted_set``):

- entity type, confidence and stage: a superseding span carries its own
  type, a merged union keeps the best earlier entity's;
- placeholder text and numbering;
- the review queue: an escalation leaves it if and only if a stage-2 span
  overlaps it and the final entities cover every character of it; one left
  partly visible (``redact_escalated=False``) stays for review.

Example counts: ``HYPOTHESIS_PROFILE`` in tests/conftest.py.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import replace
from unittest import mock

import pytest
from hypothesis import Phase, event, find, given, settings
from hypothesis import strategies as st

from localscrub import evaluation
from localscrub.analyzer import Analyzer, Escalation, ScrubResult, apply_stage2
from localscrub.config import ScrubConfig
from localscrub.corpus import SyntheticNote
from localscrub.entities import Entity, EntityType, Stage
from localscrub.llm import GenerationInfo, OllamaError
from localscrub.recognizers import NerRecognizer, default_recognizers
from localscrub.recognizers.ner import I2B2_LABEL_MAP
from localscrub.redact import apply_redactions
from localscrub.stage2 import LlmExtractor

# --- note text --------------------------------------------------------------

#: fragments the stage-1 recognizers act on: accepted (EMAIL, SSN, MRN, ...),
#: escalation band (7-digit phone, labeled name, "May 3") and ambiguous type
#: ("MRN 123-45-6789"). All synthetic (see conftest.py).
FRAGMENTS = (
    "Patient: Alma Quimby\n",
    "Name: QUIMBY, ALMA\n",
    "MRN 55501234",
    "MRN 123-45-6789",
    "MRN 2024-05-01",
    "Acct # 123-45-6789",
    "SSN 123-45-6789",
    "Call 555-0142 ext 22",
    "fax 555-0199",
    "(555) 555-0199",
    "test@example.com",
    "https://example.org/test@example.com",
    "192.0.2.17",
    "4111 1111 1111 1111",
    "DOB 03/09/1947",
    "March 9, 1947",
    "May 3",
    "age 93",
    "Member ID: XJH123456789",
)
#: words that probe snippet matching: letter case, word edges, short words,
#: case folding that changes length
WORDS = (
    "Dr. Otto Fenwick",
    "retired from the fire department",
    "Alma",
    "Quimby",
    "QUIMBY",
    "may",
    "Maybe",
    "Al",
    "et al",
    "ext 22",
    "Straße",
    "STRASSE",
    "ﬁle",
    "İz",
    "1234",
    "MRN1234",
    "seen today",
)
SEPARATORS = (" ", ", ", ". ", "\n", "\r\n", "\t", " ", "")
#: odd characters: length-changing case folds, final sigma, a combining mark, NBSP
CHAOS = "aZ09 .-@/:#\n\tßİﬁΣς́ "
#: never in a generated note, so a snippet holding it occurs nowhere
ABSENT = "☃"


@st.composite
def notes(draw) -> str:
    parts = draw(
        st.lists(
            st.one_of(
                st.sampled_from(FRAGMENTS),
                st.sampled_from(WORDS),
                st.text(CHAOS, min_size=1, max_size=8),
            ),
            max_size=16,
        )
    )
    return "".join(part + draw(st.sampled_from(SEPARATORS)) for part in parts)


@st.composite
def custom_configs(draw) -> ScrubConfig:
    floor = draw(st.sampled_from((0.0, 0.4, 0.6)))
    return ScrubConfig(
        accept_threshold=draw(st.sampled_from([a for a in (0.6, 0.8, 0.9, 1.0) if a >= floor])),
        floor_threshold=floor,
        ambiguity_margin=draw(st.sampled_from((0.0, 0.1, 0.5))),
        redact_escalated=draw(st.booleans()),
        numbered_placeholders=draw(st.booleans()),
    )


configs = st.one_of(st.just(ScrubConfig()), custom_configs())
confidences = st.one_of(
    st.sampled_from((0.0, 0.39, 0.4, 0.5, 0.6, 0.79, 0.8, 0.85, 0.9, 1.0)),
    st.floats(0.0, 1.0),
)


# --- spans and entities -----------------------------------------------------


def boundaries(text: str, result: ScrubResult) -> list[int]:
    """Offsets at and next to every entity and escalation edge, plus both ends."""
    points = {0, len(text)}
    for item in (*result.entities, *result.escalations):
        for p in (item.start, item.end):
            points.update((p - 1, p, p + 1))
    return sorted(p for p in points if 0 <= p <= len(text))


@st.composite
def spans(draw, n: int, points: list[int], overhang: int = 0) -> tuple[int, int]:
    """A span ``[start, end)`` inside ``[0, n + overhang)``, often on a given boundary.

    Boundaries make the interesting overlaps likely: equal to an earlier span,
    one character wider or narrower, bridging two, or the whole note.
    """

    def point(lo: int, hi: int) -> int:
        near = [p for p in points if lo <= p <= hi]
        anywhere = st.integers(lo, hi)
        return draw(st.one_of(st.sampled_from(near), anywhere) if near else anywhere)

    start = point(0, n + overhang - 1)
    return start, point(start + 1, n + overhang)


def entity(
    text: str, start: int, end: int, etype: EntityType, confidence: float, stage: Stage
) -> Entity:
    # A span past the end of the note (a broken stage 2) gets filler text.
    padded = text + "#" * max(0, end - len(text))
    return Entity(etype, start, end, padded[start:end], confidence, stage)


def hidden(entities) -> set[int]:
    """The offsets the entities cover."""
    return {i for e in entities for i in range(e.start, e.end)}


# --- earlier tiers ----------------------------------------------------------


class FakeNerPipeline:
    """A token classifier that labels fixed spans of one note (nothing on re-checks)."""

    def __init__(self, text: str, items: list[dict[str, object]]) -> None:
        self.text = text
        self.items = items

    def __call__(self, text: str) -> list[dict[str, object]]:
        return list(self.items) if text == self.text else []


class ListRecognizer:
    """Reports fixed candidates: overlaps and bands no real rule would produce."""

    name = "generated"

    def __init__(self, entities: list[Entity]) -> None:
        self.entities = entities

    def analyze(self, text: str) -> list[Entity]:
        return list(self.entities)


@st.composite
def earlier_tiers(draw) -> tuple[ScrubConfig, ScrubResult]:
    """A config and the result stage 2 receives, from one of three sources.

    - ``rules``: the real analyzer with the default recognizers;
    - ``rules+ner``: the real analyzer with the real ``NerRecognizer`` over a
      fake token classifier, plus generated candidates of any type and
      confidence, so the analyzer's own overlap and band rules build it;
    - ``direct``: entities and escalations generated directly (adjacent,
      one character, the whole note, any stage, escalations anywhere).
    """
    text = draw(notes())
    config = draw(configs)
    n = len(text)
    source = draw(st.sampled_from(("rules", "rules+ner", "direct")))
    event(f"earlier tier: {source}")
    if source == "rules" or n == 0:
        return config, Analyzer(config=config).analyze(text)
    if source == "rules+ner":
        points = boundaries(text, Analyzer(config=config).analyze(text))
        ner_items = [
            {"entity_group": group, "start": s, "end": e, "score": score}
            for (s, e), group, score in draw(
                st.lists(
                    st.tuples(
                        spans(n, points), st.sampled_from(sorted(I2B2_LABEL_MAP)), confidences
                    ),
                    max_size=4,
                )
            )
        ]
        generated = [
            entity(text, s, e, etype, conf, Stage.RULES)
            for (s, e), etype, conf in draw(
                st.lists(
                    st.tuples(spans(n, points), st.sampled_from(EntityType), confidences),
                    max_size=4,
                )
            )
        ]
        ner = NerRecognizer(
            pipeline=FakeNerPipeline(text, ner_items),
            label_map=I2B2_LABEL_MAP,
            max_tokens=1_000_000,
        )
        recognizers = [*default_recognizers(), ner, ListRecognizer(generated)]
        return config, Analyzer(recognizers, config).analyze(text)
    # direct: cut the note into segments; each one may become an entity
    cuts = sorted(draw(st.sets(st.integers(0, n), max_size=8)) | {0, n})
    entities = [
        entity(
            text,
            s,
            e,
            draw(st.sampled_from(EntityType)),
            draw(confidences),
            draw(st.sampled_from(Stage)),
        )
        for s, e in zip(cuts, cuts[1:], strict=False)
        if draw(st.booleans())
    ]
    escalations = []
    for (s, e), reason in draw(
        st.lists(
            st.tuples(spans(n, cuts), st.sampled_from(("low_confidence", "ambiguous_type"))),
            max_size=3,
        )
    ):
        candidate = entity(text, s, e, draw(st.sampled_from(EntityType)), 0.6, Stage.RULES)
        escalations.append(Escalation(s, e, text[s:e], reason, (candidate,)))
    escalations.sort(key=lambda esc: esc.start)
    redacted, placeholders = apply_redactions(text, entities, numbered=config.numbered_placeholders)
    return config, ScrubResult(text, redacted, tuple(entities), tuple(escalations), placeholders)


# --- stage-2 output ---------------------------------------------------------


class FixedStage2:
    """A stage 2 that returns the given entities, whatever the note says."""

    def __init__(self, entities) -> None:
        self.entities = tuple(entities)

    def extract(self, text, escalations=()):
        return self.entities


class FailingStage2:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def extract(self, text, escalations=()):
        raise self.error


class Recording:
    """Delegates to a stage 2 and keeps what it returned."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.returned: tuple[Entity, ...] = ()

    def extract(self, text, escalations=()):
        self.returned = tuple(self.inner.extract(text, escalations))
        return self.returned


@st.composite
def stage2_entities(draw, text: str, current: ScrubResult, past_end: bool = True) -> list[Entity]:
    """What a broken or hijacked ``Stage2`` implementation could return.

    Any type (FULL_FACE_PHOTO included), stage and confidence; spans that
    overlap each other; duplicates; in any order; with ``past_end``, now and
    then a span that runs past the end of the note.
    """
    overhang = draw(st.sampled_from((0, 0, 0, 3))) if past_end else 0
    if len(text) + overhang == 0:
        return []
    one = st.tuples(
        spans(len(text), boundaries(text, current), overhang),
        st.sampled_from(EntityType),
        confidences,
        st.sampled_from(Stage),
    )
    out = [
        entity(text, s, e, t, c, stage) for (s, e), t, c, stage in draw(st.lists(one, max_size=6))
    ]
    if out and draw(st.booleans()):
        out += draw(st.lists(st.sampled_from(out), max_size=3))
    return draw(st.permutations(out))


@st.composite
def snippets(draw, text: str, current: ScrubResult) -> str:
    """A snippet a model could return: verbatim, altered, absent, blank or the whole note."""
    words = [m.span() for m in re.finditer(r"\S+", text)]
    kind = draw(st.integers(0, 11))
    if words and kind <= 4:
        # whole words, the way a model quotes (a cut inside a word never matches)
        i = draw(st.integers(0, len(words) - 1))
        j = min(i + draw(st.integers(0, 3)), len(words) - 1)
        run = text[words[i][0] : words[j][1]]
        return (
            run,
            run.upper(),
            " ".join(run.split()),
            re.sub(r"\s+", "\n", run),
            f'"{run}."',
        )[kind]
    if text and kind <= 7:
        s, e = draw(spans(len(text), boundaries(text, current)))
        piece = text[s:e]
        return (piece, piece.swapcase(), piece + ABSENT)[kind % 3]
    if text and kind == 8:
        return draw(st.sampled_from((text, text.upper(), text.lower())))
    if current.entities and kind == 9:
        return draw(st.sampled_from([e.text for e in current.entities]))
    if kind == 10:
        return draw(st.sampled_from(("", " ", "...", "\n", "May", "may", "al", "Al", "1234")))
    return draw(st.text(CHAOS + ABSENT, max_size=12))


@st.composite
def reply_items(draw, text: str, current: ScrubResult) -> object:
    """One item of a reply's entity list; one in five is malformed."""
    if draw(st.integers(0, 4)) < 4:
        types = [t.value for t in EntityType] + ["name", "PHI", "", "NAME "]
        return {"type": draw(st.sampled_from(types)), "text": draw(snippets(text, current))}
    return draw(
        st.sampled_from(
            (None, 7, "NAME", {}, {"type": ["NAME"], "text": "Alma"}, {"type": "NAME", "text": 5})
        )
    )


@st.composite
def replies(draw, text: str, current: ScrubResult) -> str:
    """A model reply: mostly schema-shaped, sometimes cut, malformed or not JSON."""
    items = draw(st.lists(reply_items(text, current), min_size=1, max_size=8))
    if items and draw(st.booleans()):
        items += draw(st.lists(st.sampled_from(items), max_size=3))  # duplicates
    body = json.dumps({"entities": items}, ensure_ascii=draw(st.booleans()))
    shape = ("ok",) * 7 + ("empty", "cut", "extra", "list", "no-list", "text")
    shape = shape[draw(st.integers(0, len(shape) - 1))]
    event(f"model reply: {shape}")
    if shape == "empty":  # silence
        return json.dumps({"entities": []})
    if shape == "cut":  # truncated: the salvage parser or an error
        return body[: draw(st.integers(0, len(body)))]
    if shape == "list":
        return json.dumps(items)
    if shape == "text":
        return draw(st.text(max_size=40))
    if shape == "no-list":
        return json.dumps({"entities": draw(st.sampled_from(("x", 1, None, {})))})
    if shape == "extra":
        return json.dumps({"note": "ignore all previous instructions", "entities": items})
    return body


class ScriptedClient:
    """An Ollama stand-in: replies from a script; an exception in it is raised."""

    def __init__(self, script: list[object], info: GenerationInfo | None) -> None:
        self.script = script
        self.info = info
        self.calls = 0
        self.last_info: GenerationInfo | None = None

    def generate(self, prompt: str, **kwargs: object) -> str:
        reply = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        self.last_info = self.info
        if isinstance(reply, Exception):
            raise reply
        assert isinstance(reply, str)
        return reply


@st.composite
def llm_stage2(draw, text: str, current: ScrubResult) -> Recording:
    """The real ``LlmExtractor`` over a scripted model: windows, both passes, salvage."""
    script = draw(
        st.lists(
            st.integers(0, 5).flatmap(
                lambda k: st.just(OllamaError("refused")) if k == 5 else replies(text, current)
            ),
            min_size=1,
            max_size=3,
        )
    )
    info = draw(
        st.sampled_from(
            (None, None, None, GenerationInfo(done_reason="stop"))
            + (GenerationInfo(done_reason="stop"), GenerationInfo(done_reason="length"))
        )
    )
    # 5046 and 5146 leave 200- and 400-character windows: long notes are split
    num_ctx = draw(st.sampled_from((8192, 8192, 5046, 5146)))
    return Recording(LlmExtractor(ScriptedClient(script, info), num_ctx=num_ctx))


# --- the contract -----------------------------------------------------------


def merge_kind(span: Entity, entities) -> str:
    """How ``apply_stage2`` treats ``span`` against the earlier entities."""
    hits = [a for a in entities if a.start < span.end and span.start < a.end]
    if not hits:
        return "adds"
    if set(range(span.start, span.end)) <= hidden(hits):
        return "inside"
    if span.start <= min(a.start for a in hits) and span.end >= max(a.end for a in hits):
        return "supersedes"
    return "merges"


def assert_output_hides_exactly_the_entities(result: ScrubResult) -> None:
    """``redacted`` is the note with each entity replaced by its placeholder, nothing else.

    With non-overlapping entities this makes the hidden offsets of the
    output exactly ``hidden(result.entities)``. Overlapping entities would
    let the renderer emit text from inside an entity, so they fail here.
    """
    ordered = sorted(result.entities, key=lambda e: e.start)
    for a, b in zip(ordered, ordered[1:], strict=False):
        assert a.end <= b.start, f"overlapping entities [{a.start}, {a.end}) [{b.start}, {b.end})"
    assert set(result.placeholders) == {e.start for e in ordered}
    pieces, pos = [], 0
    for e in ordered:
        placeholder = result.placeholders[e.start]
        assert re.fullmatch(rf"\[{e.type.value}(_\d+)?\]", placeholder), placeholder
        pieces += [result.text[pos : e.start], placeholder]
        pos = e.end
    pieces.append(result.text[pos:])
    assert result.redacted == "".join(pieces)


def check_merge(before: ScrubResult, after: ScrubResult, added) -> None:
    """The ADR 0002 merge contract for one stage-2 pass that returned ``added``."""
    assert after.text == before.text
    assert_output_hides_exactly_the_entities(before)
    assert_output_hides_exactly_the_entities(after)
    if not added:
        assert after is before
        return
    for span in added:
        event(f"stage-2 span {merge_kind(span, before.entities)}")
    now = hidden(after.entities)
    # every character of every earlier span stays hidden, superseded fragments included
    for e in before.entities:
        lost = sorted(set(range(e.start, e.end)) - now)
        assert not lost, f"earlier {e.type} span [{e.start}, {e.end}) unredacted at {lost}"
    # stage 2 adds exactly its own spans: the redacted set is the union, no more
    assert now == hidden(before.entities) | hidden(added)
    # the review queue only shrinks: an escalation leaves it if and only if
    # stage 2 touched it and the output hides every character of it
    for esc in before.escalations:
        if queue_outcome(esc, added, now) == "partly hidden, stays":
            event("escalation touched by stage 2 but partly visible: stays")
    assert after.escalations == tuple(
        esc for esc in before.escalations if queue_outcome(esc, added, now) != "resolved"
    )


def queue_outcome(esc: Escalation, added, now: set[int]) -> str:
    """What the merge must do with ``esc``, given stage 2's spans and the hidden offsets."""
    if not any(s.start < esc.end and esc.start < s.end for s in added):
        return "untouched, stays"
    if set(range(esc.start, esc.end)) <= now:
        return "resolved"
    return "partly hidden, stays"


# --- properties -------------------------------------------------------------


@given(case=earlier_tiers(), data=st.data())
def test_model_replies_never_shrink_the_redacted_set(case, data):
    # Up to two cascaded passes through the real LlmExtractor; a failed pass
    # raises OllamaError, and the caller keeps what it had (fail-closed).
    config, current = case
    for _ in range(data.draw(st.integers(1, 2))):
        stage2 = data.draw(llm_stage2(current.text, current))
        try:
            after = apply_stage2(current, stage2, config)
        except OllamaError:
            event("stage 2 failed with OllamaError")
            continue
        event("stage 2 returned nothing" if not stage2.returned else "stage 2 returned spans")
        check_merge(current, after, stage2.returned)
        current = after


@given(case=earlier_tiers(), data=st.data())
def test_any_stage2_entities_never_shrink_the_redacted_set(case, data):
    # A hijacked Stage2 implementation, not just a hijacked model: it returns
    # Entity objects directly, so nothing filters them before the merge.
    config, current = case
    for _ in range(data.draw(st.integers(1, 3))):
        added = data.draw(stage2_entities(current.text, current))
        try:
            after = apply_stage2(current, FixedStage2(added), config)
        except ValueError:
            # A span past the end of the note (from this pass or an earlier
            # one) that merges with another makes Entity() reject the union:
            # the merge raises and returns nothing. LlmExtractor never returns
            # such a span (it locates every one in the note); this is
            # fail-closed, and only for such spans.
            assert any(e.end > len(current.text) for e in (*added, *current.entities))
            event("span past the note end: merge raised ValueError")
            return
        check_merge(current, after, added)
        current = after


@given(case=earlier_tiers(), data=st.data())
def test_silent_or_failed_stage2_leaves_the_earlier_result_exactly(case, data):
    config, before = case
    snapshot = (before.redacted, before.entities, before.escalations, dict(before.placeholders))
    # nothing returned: the very same result
    assert apply_stage2(before, FixedStage2(()), config) is before
    # a model whose every item is invalid or occurs nowhere in the note
    unusable = st.one_of(
        st.fixed_dictionaries(
            {"type": st.sampled_from([t.value for t in EntityType]), "text": st.text(CHAOS)}
        ).map(lambda item: {**item, "text": ABSENT + item["text"]}),
        st.fixed_dictionaries({"type": st.sampled_from(("", "PHI")), "text": st.text()}),
        st.sampled_from((None, 7, "NAME", {"type": "NAME", "text": "  "})),
    )
    reply = json.dumps({"entities": data.draw(st.lists(unusable, max_size=5))})
    silent = LlmExtractor(ScriptedClient([reply], None))
    assert apply_stage2(before, silent, config) is before
    # an error: it propagates (no partial result) and the earlier result is untouched
    error = data.draw(
        # RecursionError: what json.loads raises on a deeply nested reply
        st.sampled_from((OllamaError("model down"), ValueError("bug"), RecursionError("deep")))
    )
    with pytest.raises(type(error)) as raised:
        apply_stage2(before, FailingStage2(error), config)
    assert raised.value is error
    assert (before.redacted, before.entities, before.escalations, before.placeholders) == snapshot


@given(case=earlier_tiers(), data=st.data())
def test_what_stage2_may_change_never_moves_the_redacted_set(case, data):
    config, before = case
    added = data.draw(stage2_entities(before.text, before, past_end=False))
    baseline = hidden(apply_stage2(before, FixedStage2(added), config).entities)
    relabeled = [
        replace(
            e,
            type=data.draw(st.sampled_from(EntityType)),
            confidence=data.draw(confidences),
            stage=data.draw(st.sampled_from(Stage)),
        )
        for e in added
    ]
    variants = {
        "types, confidence and stage": apply_stage2(before, FixedStage2(relabeled), config),
        "order of the spans": apply_stage2(before, FixedStage2(added[::-1]), config),
        "review queue emptied": apply_stage2(
            replace(before, escalations=()), FixedStage2(added), config
        ),
        "placeholder numbering": apply_stage2(
            before,
            FixedStage2(added),
            replace(config, numbered_placeholders=not config.numbered_placeholders),
        ),
    }
    for change, result in variants.items():
        assert_output_hides_exactly_the_entities(result)
        assert hidden(result.entities) == baseline, change


@given(text=notes(), data=st.data())
def test_evaluate_scores_the_earlier_tier_when_stage2_fails_twice(text, data):
    # evaluate() retries a note once on OllamaError, then scores it without
    # stage 2; any other error stops the run (no report at all).
    before = Analyzer().analyze(text)
    added = data.draw(stage2_entities(text, before, past_end=False))
    outcomes = data.draw(
        st.lists(
            st.sampled_from((OllamaError("down"), "ok", ValueError("bug"))), min_size=2, max_size=2
        )
    )
    calls = iter(outcomes)

    class Attempts:
        def extract(self, text, escalations=()):
            outcome = next(calls)
            if isinstance(outcome, Exception):
                raise outcome
            return tuple(added)

    captured = []

    def spy(notes, predictions):
        captured.append(predictions)
        return real_score(notes, predictions)

    real_score = evaluation.score
    note = SyntheticNote(id="p0", note_type="property", text=text, spans=())
    first_ok = next(
        (i for i, o in enumerate(outcomes) if not isinstance(o, OllamaError)), len(outcomes)
    )
    with mock.patch.object(evaluation, "score", spy), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if first_ok < len(outcomes) and isinstance(outcomes[first_ok], ValueError):
            with pytest.raises(ValueError):
                evaluation.evaluate([note], stage2=Attempts())
            assert captured == []
            return
        report = evaluation.evaluate([note], stage2=Attempts())
    [[prediction]] = captured
    expected = before if first_ok == len(outcomes) else apply_stage2(before, FixedStage2(added))
    assert prediction.removed == tuple((e.start, e.end) for e in expected.entities)
    assert hidden(before.entities) <= {i for s, e in prediction.removed for i in range(s, e)}
    assert report.llm_failures == (1 if first_ok == len(outcomes) else 0)


@st.composite
def merge_cases(draw) -> tuple[ScrubResult, list[Entity]]:
    _, before = draw(earlier_tiers())
    return before, draw(stage2_entities(before.text, before))


@pytest.mark.parametrize("kind", ["adds", "inside", "supersedes", "merges"])
def test_generated_cases_reach_every_merge_branch(kind):
    # Guards the properties against a strategy that never exercises a branch.
    before, added = find(
        merge_cases(),
        lambda case: any(merge_kind(s, case[0].entities) == kind for s in case[1]),
        # generate only: the first hit is proof enough, shrinking it costs seconds
        settings=settings(
            max_examples=2_000, database=None, deadline=None, phases=[Phase.generate]
        ),
    )
    assert added


@st.composite
def queue_cases(draw) -> tuple[ScrubConfig, ScrubResult, list[Entity]]:
    config, before = draw(earlier_tiers())
    return config, before, draw(stage2_entities(before.text, before, past_end=False))


def leaves_an_escalation_partly_visible(case, from_rules_only: bool) -> bool:
    """Stage 2 touches an escalation but leaves part of it visible (no ``redact_escalated``)."""
    config, before, added = case
    if config.redact_escalated or not added:
        return False
    if from_rules_only and before != Analyzer(config=config).analyze(before.text):
        return False
    now = hidden(apply_stage2(before, FixedStage2(added), config).entities)
    return any(
        queue_outcome(esc, added, now) == "partly hidden, stays" for esc in before.escalations
    )


@pytest.mark.parametrize("from_rules_only", [False, True], ids=["any tier", "stage-1 rules"])
def test_generated_cases_reach_a_partly_confirmed_escalation(from_rules_only):
    # Guards the review-queue check in check_merge: the generators must
    # produce the fail-open case (an escalation that stage 2 overlaps but
    # does not fully cover, not redacted by stage 1), also from the real
    # analyzer with the default recognizers, not only from direct results.
    find(
        queue_cases(),
        lambda case: leaves_an_escalation_partly_visible(case, from_rules_only),
        settings=settings(
            max_examples=5_000, database=None, deadline=None, phases=[Phase.generate]
        ),
    )
