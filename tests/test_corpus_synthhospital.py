import hashlib
import json

import pytest

from localscrub.corpus import mtsamples
from localscrub.corpus.generator import GoldSpan
from localscrub.corpus.synthhospital import build_benchmark, load_encounters
from localscrub.corpus.values import Fabricator
from localscrub.entities import EntityType

# Invented notes in the Synthetic Hospital layout (test-data policy: nothing
# copied from the corpus itself). Padded to clear the default length band.
BODY = (
    "CHIEF COMPLAINT:\nRoutine follow-up visit\n\n"
    "HISTORY OF PRESENT ILLNESS:\nThe patient reports gradual improvement. "
    "No new symptoms were noted today. Sleep and appetite are unchanged.\n\n"
    "PAST MEDICAL HISTORY:\n- Seasonal allergies (diagnosed 2020-03-01)\n\n"
    "ASSESSMENT AND PLAN:\nSymptoms are improving on current therapy. "
    "Continue the current regimen. Reassess at the next visit.\n\n"
) * 2

ATTENDINGS = ("Dr. Avery Quill", "Dr. Jordan Vance", "Dr. Morgan Hale", "Dr. Riley Stone")


def _note(date: str, attending: str, provider_line: str | None = None) -> str:
    provider = provider_line if provider_line is not None else f"{attending}, MD"
    return (
        f"ENCOUNTER NOTE\nDate: {date}\nProvider: {provider}\n"
        f"Department: Testing\nVisit Type: outpatient\n\n{BODY}"
    )


def _encounter(encounter_id: int, date: str, attending: str, text: str) -> dict[str, object]:
    return {
        "encounter_id": encounter_id,
        "encounter_date": date,
        "attending_name": attending,
        "note_text": text,
    }


@pytest.fixture
def jsonl_path(tmp_path):
    path = tmp_path / "patient_profiles.jsonl"
    patients = [
        {
            "patient_id": 1,
            "encounters": [
                _encounter(10, "2021-02-03", ATTENDINGS[0], _note("2021-02-03", ATTENDINGS[0])),
                _encounter(11, "2021-05-09", ATTENDINGS[1], _note("2021-05-09", ATTENDINGS[1])),
                _encounter(12, "2021-06-01", ATTENDINGS[0], "too short"),  # filtered out
            ],
        },
        {
            "patient_id": 2,
            "encounters": [
                _encounter(20, "2022-11-30", ATTENDINGS[2], _note("2022-11-30", ATTENDINGS[2])),
                # header does not carry the record's provider: no native name span
                _encounter(
                    21,
                    "2023-01-15",
                    ATTENDINGS[3],
                    _note("2023-01-15", ATTENDINGS[3], provider_line="On-call team"),
                ),
            ],
        },
    ]
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for patient in patients:
            fh.write(json.dumps(patient) + "\n")
    return path


def test_load_encounters_filters_by_length_and_keeps_order(jsonl_path):
    encounters = load_encounters(jsonl_path)
    assert [e.encounter_id for e in encounters] == [10, 11, 20, 21]
    assert [e.patient_id for e in encounters] == [1, 1, 2, 2]
    assert load_encounters(jsonl_path, min_chars=1, max_chars=5) == []


def test_native_header_spans_are_exact(jsonl_path):
    first, _, _, mismatch = load_encounters(jsonl_path)
    assert [(s.type, s.text) for s in first.native_spans] == [
        (EntityType.DATE, "2021-02-03"),
        (EntityType.NAME, "Avery Quill"),  # the title stays outside the span
    ]
    for span in first.native_spans:
        assert first.text[span.start : span.end] == span.text
        assert span.end <= first.body_start
    assert first.text[first.body_start :].startswith("CHIEF COMPLAINT:")
    # a header that does not repeat the record field verbatim yields no span
    assert [s.type for s in mismatch.native_spans] == [EntityType.DATE]


def test_benchmark_is_deterministic(jsonl_path):
    a = build_benchmark(jsonl_path, 4, seed=5, injections=3)
    b = build_benchmark(jsonl_path, 4, seed=5, injections=3)
    assert a == b
    assert a != build_benchmark(jsonl_path, 4, seed=6, injections=3)


def test_gold_spans_slice_exactly(jsonl_path):
    notes = build_benchmark(jsonl_path, 4, seed=1, injections=6)
    for note in notes:
        assert note.note_type == "synthhospital"
        assert note.id.startswith("sh-")
        for span in note.spans:
            assert note.text[span.start : span.end] == span.text
        assert list(note.spans) == sorted(note.spans, key=lambda s: s.start)
    # native header identifiers are in the gold next to the injected ones
    texts = {s.text for note in notes for s in note.spans}
    assert {"2021-02-03", "Avery Quill", "Jordan Vance", "Morgan Hale"} <= texts
    assert "Riley Stone" not in texts


def test_injections_stay_out_of_the_header_block(jsonl_path):
    for note in build_benchmark(jsonl_path, 4, seed=2, injections=20):
        start = note.text.index("ENCOUNTER NOTE")
        end = note.text.index("CHIEF COMPLAINT:")
        header = note.text[start:end]
        assert header.count("\n") == 6
        assert header.endswith("Visit Type: outpatient\n\n")


def test_base_prose_survives_injection(jsonl_path):
    [note] = build_benchmark(jsonl_path, 1, seed=3, injections=0)
    assert note.text.endswith(BODY.strip())
    types = {s.type for s in note.spans}
    assert {EntityType.NAME, EntityType.MRN, EntityType.DATE} <= types


def test_count_exceeding_pool_rejected(jsonl_path):
    with pytest.raises(ValueError, match="only 4 encounters qualify"):
        build_benchmark(jsonl_path, 10)


def test_inject_rejects_base_span_past_body_start():
    import random

    fab = Fabricator(random.Random(0))
    span = GoldSpan(EntityType.DATE, 0, 10, "2021-02-03")
    with pytest.raises(ValueError, match="body_start"):
        mtsamples.inject("2021-02-03 was the visit. More text.", fab, 1, base_spans=(span,))


def test_fetch_verifies_the_pinned_checksum(tmp_path, monkeypatch):
    from localscrub.corpus import synthhospital

    path = tmp_path / "patient_profiles.jsonl"
    path.write_text("content", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        synthhospital.fetch(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(synthhospital, "SYNTHHOSPITAL_SHA256", digest)
    assert synthhospital.fetch(path) == path
