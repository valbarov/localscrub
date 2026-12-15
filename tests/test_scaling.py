"""Linear-time guards: adversarial input must not take quadratic time.

The faster code paths must find exactly what the old ones found, so each
one is checked against a copy of the code it replaced (``_reference_*``
below) on thousands of random inputs. The wall-clock tests use bounds far
above the measured times (see each comment) and the best of a few runs, so
a slow or busy CI machine does not fail them; deselect with ``-m "not perf"``.
"""

from __future__ import annotations

import random
import re
import string
import time

import pytest

from localscrub.analyzer import Analyzer, Escalation, ScrubResult, apply_stage2, scrub
from localscrub.config import ScrubConfig
from localscrub.entities import Entity, EntityType, Stage
from localscrub.recognizers import (
    AccessionIdRecognizer,
    AccountNumberRecognizer,
    EmailRecognizer,
    HealthPlanIdRecognizer,
    LabeledIdRecognizer,
    LicenseNumberRecognizer,
    MrnRecognizer,
    RegexRecognizer,
    SsnRecognizer,
    default_recognizers,
)
from localscrub.recognizers.base import _mask_dead_runs

# --- reference copies of the replaced code (quadratic, kept only for checking) ---


def _reference_apply_redactions(text, entities, numbered=True):
    ordered = sorted(entities, key=lambda e: e.start)
    counters: dict = {}
    assigned: dict = {}
    placeholders: dict = {}
    for entity in ordered:
        if numbered:
            key = (entity.type, entity.text)
            if key not in assigned:
                counters[entity.type] = counters.get(entity.type, 0) + 1
                assigned[key] = f"[{entity.type.value}_{counters[entity.type]}]"
            placeholders[entity.start] = assigned[key]
        else:
            placeholders[entity.start] = f"[{entity.type.value}]"
    redacted = text
    for entity in reversed(ordered):
        redacted = redacted[: entity.start] + placeholders[entity.start] + redacted[entity.end :]
    return redacted, placeholders


def _reference_analyze(text, recognizers, config):
    candidates = [
        entity
        for recognizer in recognizers
        for entity in recognizer.analyze(text)
        if entity.confidence >= config.floor_threshold
    ]
    candidates.sort(key=lambda e: (-e.confidence, e.start - e.end, e.start))
    accepted: list[tuple[Entity, list[Entity]]] = []
    escalations: list[Escalation] = []
    for candidate in candidates:
        hits = [
            i
            for i, (a, _) in enumerate(accepted)
            if a.start < candidate.end and candidate.start < a.end
        ]
        if not hits:
            accepted.append((candidate, [candidate]))
            continue
        winner = accepted[hits[0]][0]
        if (
            candidate.type != winner.type
            and winner.confidence - candidate.confidence <= config.ambiguity_margin
        ):
            escalations.append(
                Escalation(
                    start=candidate.start,
                    end=candidate.end,
                    text=candidate.text,
                    reason="ambiguous_type",
                    candidates=(winner, candidate),
                )
            )
        if candidate.confidence < config.accept_threshold and not config.redact_escalated:
            continue
        group = [accepted[i][0] for i in hits]
        inside = sum(min(candidate.end, a.end) - max(candidate.start, a.start) for a in group)
        if inside == candidate.end - candidate.start:
            continue
        start = min(candidate.start, *(a.start for a in group))
        end = max(candidate.end, *(a.end for a in group))
        contains_all = (start, end) == (candidate.start, candidate.end)
        etype = candidate.type if contains_all else winner.type
        merged = Entity(etype, start, end, text[start:end], winner.confidence, winner.stage)
        parts = [p for i in hits for p in accepted[i][1]] + [candidate]
        accepted[hits[0]] = (merged, parts)
        for i in reversed(hits[1:]):
            del accepted[i]

    final = [e for e, _ in accepted if e.confidence >= config.accept_threshold]
    low_band = [e for e, _ in accepted if e.confidence < config.accept_threshold]
    flagged = {(e.start, e.end) for e in escalations}
    band_parts: list[Entity] = []
    for entity, parts in accepted:
        if entity.confidence < config.accept_threshold:
            continue
        for p in parts:
            if p.confidence < config.accept_threshold and (p.start, p.end) not in flagged:
                flagged.add((p.start, p.end))
                band_parts.append(p)
    escalations.extend(
        Escalation(start=e.start, end=e.end, text=e.text, reason="low_confidence", candidates=(e,))
        for e in [*low_band, *band_parts]
    )
    to_redact = final + low_band if config.redact_escalated else final
    to_redact.sort(key=lambda e: e.start)
    redacted, placeholders = _reference_apply_redactions(
        text, to_redact, numbered=config.numbered_placeholders
    )
    escalations.sort(key=lambda e: e.start)
    return ScrubResult(text, redacted, tuple(to_redact), tuple(escalations), placeholders)


def _reference_apply_stage2(result, extracted, cfg):
    extracted = tuple(extracted)
    if not extracted:
        return result
    entities = list(result.entities)
    for e in extracted:
        hits = [a for a in entities if e.start < a.end and a.start < e.end]
        if not hits:
            entities.append(e)
            continue
        inside = sum(min(e.end, a.end) - max(e.start, a.start) for a in hits)
        if inside == e.end - e.start:
            continue
        start = min(e.start, *(a.start for a in hits))
        end = max(e.end, *(a.end for a in hits))
        if (start, end) == (e.start, e.end):
            merged = e
        else:
            best = min(hits, key=lambda a: (a.stage is not Stage.RULES, -a.confidence, a.start))
            merged = Entity(
                best.type, start, end, result.text[start:end], best.confidence, best.stage
            )
        hit_ids = {id(a) for a in hits}
        entities = [a for a in entities if id(a) not in hit_ids] + [merged]
    entities.sort(key=lambda e: e.start)
    # since 0.4.1 a confirmed escalation is resolved only if fully covered
    hidden = {i for a in entities for i in range(a.start, a.end)}
    remaining = tuple(
        esc
        for esc in result.escalations
        if not any(esc.start < e.end and e.start < esc.end for e in extracted)
        or not set(range(esc.start, esc.end)) <= hidden
    )
    redacted, placeholders = _reference_apply_redactions(
        result.text, entities, numbered=cfg.numbered_placeholders
    )
    return ScrubResult(result.text, redacted, tuple(entities), remaining, placeholders)


_REFERENCE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def _reference_ssn(text):
    kept: list[Entity] = []
    raw = RegexRecognizer.analyze(SsnRecognizer(), text)
    for entity in sorted(raw, key=lambda e: -e.confidence):
        if not any(entity.start < k.end and entity.end > k.start for k in kept):
            kept.append(entity)
    return sorted(kept, key=lambda e: e.start)


# --- random inputs ---------------------------------------------------------------

_TYPES = (EntityType.DATE, EntityType.PHONE, EntityType.MRN, EntityType.NAME)
#: confidences on and around the default thresholds (0.4 floor, 0.8 accept,
#: 0.1 margin), so ties and boundary comparisons are common
_CONFIDENCES = (0.3, 0.39, 0.4, 0.45, 0.5, 0.7, 0.7, 0.75, 0.79, 0.8, 0.8, 0.85, 0.9, 0.9, 1.0)


class _Fixed:
    name = "fixed"

    def __init__(self, entities):
        self.entities = entities

    def analyze(self, text):
        return list(self.entities)


def _random_entity(rng, text, stage=Stage.RULES, max_len=12):
    start = rng.randrange(len(text) - 1)
    end = rng.randint(start + 1, min(len(text), start + rng.randint(1, max_len)))
    conf = rng.choice(_CONFIDENCES) if rng.random() < 0.8 else round(rng.random(), 2)
    return Entity(rng.choice(_TYPES), start, end, text[start:end], conf, stage)


def _random_candidates(rng, text):
    entities = [_random_entity(rng, text) for _ in range(rng.randint(0, 18))]
    for e in list(entities):
        if rng.random() < 0.15:  # the same span from another recognizer
            other = Entity(rng.choice(_TYPES), e.start, e.end, e.text, e.confidence, e.stage)
            entities.append(other)
    # several recognizers, so equal sort keys keep recognizer order
    cut = rng.randint(0, len(entities))
    return [_Fixed(entities[:cut]), _Fixed(entities[cut:])]


def _random_config(rng):
    return ScrubConfig(
        accept_threshold=rng.choice((0.8, 0.8, 0.7, 0.9)),
        floor_threshold=rng.choice((0.4, 0.4, 0.3)),
        ambiguity_margin=rng.choice((0.1, 0.1, 0.0, 0.2)),
        redact_escalated=rng.random() < 0.5,
        numbered_placeholders=rng.random() < 0.7,
    )


def _random_text(rng, n):
    # few distinct letters, so equal entity texts (shared placeholders) occur
    return "".join(rng.choice("ab ") for _ in range(n))


def test_overlap_resolution_matches_the_reference_on_random_candidates():
    rng = random.Random(20261204)
    for _ in range(6000):
        text = _random_text(rng, rng.randint(8, 60))
        recognizers = _random_candidates(rng, text)
        config = _random_config(rng)
        expected = _reference_analyze(text, recognizers, config)
        got = Analyzer(recognizers=recognizers, config=config).analyze(text)
        assert got == expected, (text, [r.entities for r in recognizers], config)


def test_overlap_resolution_matches_the_reference_on_real_recognizers():
    rng = random.Random(7)
    pieces = [
        "2024-03-15", "03/15/2024", "3/15", "555-0142", "555-123-4567", "123-45-6789",
        "MRN: 4859302", "alma@example.org", "https://example.org/a@b.org", "192.0.2.7",
        "4111 1111 1111 1111", "acct 99-1234", "92 years old", "March 15", " ", "\n",
        "Patient: Alma Quimby\n", "x", ".", "-", "1", ":",
    ]  # fmt: skip
    recognizers = default_recognizers()
    for _ in range(1500):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 25)))
        config = _random_config(rng)
        expected = _reference_analyze(text, recognizers, config)
        assert Analyzer(config=config).analyze(text) == expected, text


def _random_stage1(rng, text, config):
    """A stage-1 result: random non-overlapping entities, or a real analyze run."""
    if rng.random() < 0.5:
        return Analyzer(recognizers=_random_candidates(rng, text), config=config).analyze(text)
    entities: list[Entity] = []
    pos = 0
    while pos < len(text) - 1 and rng.random() < 0.85:
        start = rng.randint(pos, min(len(text) - 1, pos + 6))
        end = rng.randint(start + 1, min(len(text), start + 8))
        stage = Stage.RULES if rng.random() < 0.8 else Stage.LLM
        conf = rng.choice(_CONFIDENCES)
        entities.append(Entity(rng.choice(_TYPES), start, end, text[start:end], conf, stage))
        pos = end if rng.random() < 0.3 else end + rng.randint(1, 4)  # some adjacent
    escalations = tuple(
        Escalation(e.start, e.end, e.text, "low_confidence", (e,))
        for e in (_random_entity(rng, text) for _ in range(rng.randint(0, 5)))
    )
    rng.shuffle(entities)  # apply_stage2 must not rely on the input order
    redacted, placeholders = _reference_apply_redactions(text, entities)
    return ScrubResult(text, redacted, tuple(entities), escalations, placeholders)


def test_apply_stage2_matches_the_reference_on_random_spans():
    rng = random.Random(4152)
    for _ in range(6000):
        text = _random_text(rng, rng.randint(8, 60))
        config = _random_config(rng)
        base = _random_stage1(rng, text, config)
        extracted = [
            _random_entity(rng, text, Stage.LLM, max_len=rng.choice((4, 12, 30)))
            for _ in range(rng.randint(0, 8))
        ]
        expected = _reference_apply_stage2(base, extracted, config)
        got = apply_stage2(base, _Stage2(extracted), config)
        assert got == expected, (text, base.entities, extracted)


class _Stage2:
    def __init__(self, entities):
        self.entities = entities

    def extract(self, text, escalations):
        return self.entities


def test_email_matches_the_unbounded_pattern_on_random_text():
    rng = random.Random(5)
    alphabet = "ab1._%+-@ =<>:(),xy" + "@."
    recognizer = EmailRecognizer()
    for _ in range(20000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        expected = [m.span() for m in _REFERENCE_EMAIL.finditer(text)]
        assert [(e.start, e.end) for e in recognizer.analyze(text)] == expected, text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<alma@example.org>", ["alma@example.org"]),
        ("mailto:alma@example.org", ["alma@example.org"]),
        ("name=alma@example.org;", ["alma@example.org"]),
        ("(alma@example.org), x", ["alma@example.org"]),
        ("see:alma.quimby+tag@mail.example.org.", ["alma.quimby+tag@mail.example.org"]),
        # a scan resumes after a match, so a second address may abut the first
        ("a@example.org_b@example.com", ["a@example.org", "_b@example.com"]),
        ("a@example.org.@example.com", ["a@example.org", ".@example.com"]),
    ],
)
def test_email_boundaries(text, expected):
    assert [e.text for e in EmailRecognizer().analyze(text)] == expected


def test_email_with_a_long_local_part_is_taken_whole():
    local = "a" * 100  # over the 64-character RFC limit: still taken whole, no tail left
    text = f"x {local}@example.org y"
    [email] = EmailRecognizer().analyze(text)
    assert email.text == f"{local}@example.org"
    assert scrub(text).redacted == "x [EMAIL_1] y"


def test_ssn_deduplication_matches_the_reference():
    rng = random.Random(9)
    pieces = ["123-45-6789", "123456789", "123.45.6789", "SSN: ", "ssn ", "-", " ", "1", "."]
    recognizer = SsnRecognizer()
    for _ in range(3000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 12)))
        assert recognizer.analyze(text) == _reference_ssn(text), text


_LABELED = (
    MrnRecognizer,
    AccountNumberRecognizer,
    LicenseNumberRecognizer,
    HealthPlanIdRecognizer,
    AccessionIdRecognizer,
    LabeledIdRecognizer,
)
_LABELS = (
    "MRN", "mrn", "record #", "patient identifier", "acct", "account number", "NPI",
    "licensenumber", "memberid", "beneficiarynumber", "specimenid", "accessionnumber",
    "medicalrecord", "chartno", "ptid", "MR#", "insurance", "insurancepolicynumber",
    "healthplan", "ins", "encounternumber", "visitid", "CSN", "ID:", "ID#",
)  # fmt: skip


def test_labeled_ids_match_the_plain_scan_on_long_runs():
    rng = random.Random(4859302)
    pieces = [
        *_LABELS, *(f"{label}-" * 45 for label in _LABELS), "-" * 140, "ab" * 70,
        "x/" * 70, "is", ": ", " ", "#", "-", "/", ".", "\n", "1", "A1", "12/34",
        # a value whose tail is a long run with no digit after it
        *(f"{label}: A1" + "ab-" * 50 for label in _LABELS),
        *(f"{label} 7" + "x/y-" * 40 for label in _LABELS),
        # a non-ASCII digit, and two letters that [A-Za-z] matches under re.I
        "\u0663", "\u212a", "\u017f",
    ]  # fmt: skip
    masked = 0
    for _ in range(600):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 20)))
        for cls in _LABELED:
            fast, plain = cls(), cls()
            plain.value_lead = None  # the plain finditer scan
            assert fast.analyze(text) == plain.analyze(text), (cls.__name__, text)
            lead = cls.value_lead
            assert lead is not None
            masked += _mask_dead_runs(text, lead, cls.patterns[0].regex.flags) is not text
    assert masked > 1000  # the masked scan really ran


# --- wall-clock bounds -------------------------------------------------------------

_N = 200_000


def _best_of(fn, text, runs=3):
    best = float("inf")
    for _ in range(runs):
        start = time.perf_counter()
        fn(text)
        best = min(best, time.perf_counter() - start)
    return best


def _base64_like(n):
    rng = random.Random(0)
    return "".join(rng.choice(string.ascii_letters + string.digits + "+/") for _ in range(n))


@pytest.mark.perf
@pytest.mark.parametrize(
    "text",
    [
        pytest.param("a" * _N, id="letter-run"),
        pytest.param(_base64_like(_N), id="base64"),
        pytest.param(("a." * _N)[:_N], id="dotted"),
        pytest.param(("x@y." * _N)[:_N], id="email-chain"),
    ],
)
def test_email_is_linear_on_long_local_part_runs(text):
    # 200k characters: about 0.1 s for the address chain and a few ms for the
    # runs after the fix; before, the runs took 8-15 s at 100k (quadratic)
    assert _best_of(EmailRecognizer().analyze, text) < 2.0


@pytest.mark.perf
def test_dense_dates_scrub_in_linear_time():
    text = ("2024-03-15 " * _N)[:_N]  # about 18k accepted dates
    # about 0.6 s after the fix; about 13 s before (overlap scan + redaction)
    assert _best_of(scrub, text, runs=2) < 6.0


@pytest.mark.perf
def test_dense_ssns_deduplicate_in_linear_time():
    text = ("123-45-6789 " * _N)[:_N]  # about 17k SSNs
    # about 0.13 s after the fix; about 10 s before
    assert _best_of(SsnRecognizer().analyze, text, runs=2) < 2.0


@pytest.mark.perf
def test_many_stage2_spans_merge_in_linear_time():
    text = "ab " * 20_000
    base = scrub(text)
    extracted = [
        Entity(EntityType.NAME, i, i + 2, "ab", 0.85, Stage.LLM) for i in range(0, len(text), 3)
    ]
    start = time.perf_counter()
    result = apply_stage2(base, _Stage2(extracted))
    elapsed = time.perf_counter() - start
    assert len(result.entities) == 20_000
    # about 0.02 s after the fix; about 7.5 s before
    assert elapsed < 2.0


@pytest.mark.perf
@pytest.mark.parametrize("cls", _LABELED, ids=lambda c: c.__name__)
@pytest.mark.parametrize("label", ["MRN", "acct", "NPI", "memberid", "specimenid"])
def test_labeled_ids_are_linear_on_label_runs_without_a_digit(cls, label):
    text = (f"{label}-" * _N)[:_N]
    # at most 0.15 s after the fix; before, the matching recognizer took
    # 0.6 s at 20k characters and grew 4x per doubling
    assert _best_of(cls().analyze, text, runs=2) < 2.0


@pytest.mark.perf
@pytest.mark.parametrize("cls", _LABELED, ids=lambda c: c.__name__)
@pytest.mark.parametrize(
    "label",
    ["MRN", "account", "license number", "member id", "accession number", "insurance", "visit id"],
)
def test_labeled_ids_are_linear_on_spaces_after_a_label(cls, label):
    # A label, a long run of spaces and no value, a few times over. A few ms
    # after the fix. Before, each separator part was its own \s*, so the run
    # was split every possible way: with three labels, MrnRecognizer took
    # 9.6 s at 8,000 spaces each (4x per doubling) and AccountNumberRecognizer
    # 225 s at 2,000 spaces each.
    text = (label + " " * 20_000 + "x ") * 5
    assert _best_of(cls().analyze, text, runs=2) < 2.0
