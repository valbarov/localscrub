import pytest

from localscrub.analyzer import scrub
from localscrub.entities import EntityType, Stage
from localscrub.recognizers import NerBackend, NerRecognizer, default_recognizers
from localscrub.recognizers.ner import (
    I2B2_LABEL_MAP,
    OPENMED_LABEL_MAP,
    label_map_for,
    onnx_cache_dir,
)

NOTE = "Pt Alma Quimby lives at 4050 Mossbank Blvd, Cedar Vale, OH 86484 today."


class FakePipeline:
    def __init__(self, items):
        self.items = items
        self.calls = 0

    def __call__(self, text):
        self.calls += 1
        return self.items


def item(group, start, end, score=0.99):
    return {"entity_group": group, "start": start, "end": end, "score": score}


def test_label_mapping_and_stage():
    pipe = FakePipeline([item("PATIENT", 3, 14), item("LOC", 24, 41)])
    [name, geo] = NerRecognizer(pipeline=pipe).analyze(NOTE)
    assert name.type is EntityType.NAME
    assert name.text == "Alma Quimby"
    assert geo.type is EntityType.GEO_SUBDIVISION
    assert name.stage is Stage.RULES


def test_unmapped_labels_ignored():
    # Regex recognizers own dates/ages; the model's AGE/DATE labels must not leak in.
    pipe = FakePipeline([item("AGE", 0, 2), item("DATE", 66, 71)])
    assert NerRecognizer(pipeline=pipe).analyze(NOTE) == []


def test_facility_and_employer_labels_map_to_name():
    # Safe Harbor (A) covers employer and facility names, not just the patient's.
    text = "Seen at Lakeside Family Clinic; retired from the fire department."
    pipe = FakePipeline([item("HOSP", 8, 30), item("PATORG", 49, 64)])
    [facility, employer] = NerRecognizer(pipeline=pipe).analyze(text)
    assert facility.type is EntityType.NAME
    assert facility.text == "Lakeside Family Clinic"
    assert employer.type is EntityType.NAME
    assert employer.text == "fire department"


def test_adjacent_same_type_spans_merge():
    # "4050 Mossbank Blvd" + "Cedar Vale" + "OH 86484" -> one address span.
    pipe = FakePipeline([item("LOC", 24, 42), item("LOC", 44, 54), item("LOC", 56, 64, score=0.91)])
    [geo] = NerRecognizer(pipeline=pipe).analyze(NOTE)
    assert geo.text == "4050 Mossbank Blvd, Cedar Vale, OH 86484"
    assert geo.confidence == pytest.approx(0.91)  # merged span keeps the weakest score


def test_different_types_do_not_merge():
    pipe = FakePipeline([item("PATIENT", 3, 14), item("LOC", 16, 21)])
    entities = NerRecognizer(pipeline=pipe).analyze(NOTE)
    assert len(entities) == 2


def test_distant_same_type_spans_do_not_merge():
    pipe = FakePipeline([item("LOC", 24, 42), item("LOC", 56, 64)])
    entities = NerRecognizer(pipeline=pipe).analyze(NOTE)
    assert len(entities) == 2


def test_no_merge_across_newlines_or_periods():
    # A name-in-email and the next paragraph's name must never merge into one
    # span; gluing them once cost EMAIL recall 1.00 -> 0.53 in the 50-note
    # eval. The email-shaped "name" is dropped outright (@ filter).
    text = "mail hollis.sablewood@example.org.\n\nQuentin Okafor signed."
    pipe = FakePipeline([item("PATIENT", 5, 33), item("PATIENT", 36, 50)])
    entities = NerRecognizer(pipeline=pipe).analyze(text)
    assert [e.text for e in entities] == ["Quentin Okafor"]


class MappingPipeline:
    """Input-aware fake: the recognizer's spillover recheck sends a group's
    later lines back through the pipeline, so the fake must answer per-input
    the way the real model would."""

    def __init__(self, by_text):
        self.by_text = by_text
        self.calls = []

    def __call__(self, text):
        self.calls.append(text)
        return self.by_text.get(text, [])


def test_single_model_group_split_at_newlines():
    # The pipeline itself can aggregate one label run across a paragraph
    # break; the recognizer must split it back into per-line spans (the
    # email-shaped line is dropped by the @ filter, and the spillover line
    # survives because the model still labels it in isolation).
    text = "mail hollis.sablewood@example.org.\n\nQuentin Okafor signed."
    pipe = MappingPipeline(
        {
            text: [item("PATIENT", 5, 50)],
            "Quentin Okafor signed.": [item("PATIENT", 0, 14)],
        }
    )
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.text == "Quentin Okafor"
    assert text[entity.start : entity.end] == entity.text


def test_spillover_bleed_dropped_when_line_recheck_is_silent():
    # The tokenizer glues "\nMRN:" onto the name's last token; in isolation
    # the model does not label "MRN" a name, so the bled fragment must go.
    text = "Patient: Ann Cole\nMRN: 8842917"
    pipe = MappingPipeline(
        {
            text: [item("PATIENT", 9, 21)],  # 'Ann Cole\nMRN'
            "MRN: 8842917": [item("ID", 5, 12)],  # ID is unmapped anyway
        }
    )
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.text == "Ann Cole"
    assert "MRN: 8842917" in pipe.calls  # the recheck actually ran


def test_spillover_recheck_uses_the_lines_own_spans():
    # The recheck's isolated-line detection wins over the bled fragment's
    # boundaries: it may extend past the fragment to the full identifier.
    text = "Signed by Rex Ames\nDr. Ada Barr, attending"
    pipe = MappingPipeline(
        {
            text: [item("STAFF", 10, 26)],  # 'Rex Ames\nDr. Ada'
            "Dr. Ada Barr, attending": [item("STAFF", 4, 12)],  # 'Ada Barr'
        }
    )
    entities = NerRecognizer(pipeline=pipe).analyze(text)
    assert [e.text for e in entities] == ["Rex Ames", "Ada Barr"]


def test_middle_initial_joins_name_spans():
    # 'Marcus T.' + 'Whitfield' is one person; the period after a single
    # capital letter is an initial's, not a sentence boundary's.
    text = "Patient: Marcus T. Whitfield presented today."
    pipe = FakePipeline([item("PATIENT", 9, 18), item("PATIENT", 19, 28)])
    [name] = NerRecognizer(pipeline=pipe).analyze(text)
    assert name.text == "Marcus T. Whitfield"
    assert text[name.start : name.end] == name.text


def test_sentence_period_still_separates_names():
    # A period after a full word ends the sentence; the names on either
    # side are different people and must not merge.
    text = "Consulted Rex. Quimby will follow up."
    pipe = FakePipeline([item("PATIENT", 10, 14), item("PATIENT", 15, 21)])
    entities = NerRecognizer(pipeline=pipe).analyze(text)
    assert [e.text for e in entities] == ["Rex", "Quimby"]


def test_email_beats_name_in_email_adjudication():
    # The model labels the email's local part as a patient name; the EMAIL
    # detection must still win the overlap and keep its type.
    text = "Send to hollis.sablewood@example.org today."
    pipe = FakePipeline([item("PATIENT", 8, 36)])
    recognizers = (*default_recognizers(), NerRecognizer(pipeline=pipe))
    result = scrub(text, recognizers=recognizers)
    [email] = [e for e in result.entities if e.text == "hollis.sablewood@example.org"]
    assert email.type is EntityType.EMAIL


def test_whitespace_trimmed_and_confidence_capped():
    text = "at  Cedar Vale  now"
    pipe = FakePipeline([{"entity_group": "LOC", "start": 2, "end": 16, "score": 0.9999}])
    [geo] = NerRecognizer(pipeline=pipe).analyze(text)
    assert geo.text == "Cedar Vale"
    assert text[geo.start : geo.end] == "Cedar Vale"
    assert geo.confidence == pytest.approx(0.95)


def test_low_score_lands_in_escalation_band():
    pipe = FakePipeline([item("PATIENT", 3, 14, score=0.6)])
    recognizers = (*default_recognizers(), NerRecognizer(pipeline=pipe))
    result = scrub(NOTE, recognizers=recognizers)
    assert any(esc.text == "Alma Quimby" for esc in result.escalations)
    assert "Alma Quimby" not in result.redacted  # fail-closed redaction


def test_integrates_with_default_recognizers():
    pipe = FakePipeline([item("PATIENT", 3, 14)])
    recognizers = (*default_recognizers(), NerRecognizer(pipeline=pipe))
    result = scrub(NOTE + " Contact test@example.com.", recognizers=recognizers)
    types = {e.type for e in result.entities}
    assert EntityType.NAME in types
    assert EntityType.EMAIL in types


def test_backend_is_validated():
    with pytest.raises(ValueError):
        NerRecognizer(pipeline=FakePipeline([]), backend="tensorrt")


def test_explicit_pipeline_skips_loading_for_any_backend():
    # No extra installed in CI; an injected pipeline must never trigger a load.
    rec = NerRecognizer(pipeline=FakePipeline([]), backend="onnx")
    assert rec.backend is NerBackend.ONNX
    assert rec.analyze(NOTE) == []


def test_onnx_cache_dir_honours_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALSCRUB_CACHE", str(tmp_path))
    assert onnx_cache_dir("obi/deid_roberta_i2b2") == (
        tmp_path / "onnx" / "obi--deid_roberta_i2b2-int8"
    )


def test_label_map_detected_from_model_labels():
    assert label_map_for(["O", "B-PATIENT", "I-PATIENT", "B-LOC"]) is I2B2_LABEL_MAP
    assert label_map_for(["O", "first_name", "city", "ssn"]) is OPENMED_LABEL_MAP
    with pytest.raises(ValueError):
        label_map_for(["O", "PER", "ORG"])


def test_label_map_detected_from_pipeline_config():
    class Config:
        id2label = {0: "O", 1: "first_name", 2: "last_name", 3: "city", 4: "state"}

    class Model:
        config = Config()

    pipe = FakePipeline(
        [
            item("first_name", 3, 7),
            item("last_name", 8, 14),
            item("street_address", 24, 42),
            item("city", 44, 54),
            item("state", 56, 58),
            item("postcode", 59, 64),
        ]
    )
    pipe.model = Model()
    rec = NerRecognizer(pipeline=pipe)
    assert rec.label_map is OPENMED_LABEL_MAP
    [name, geo] = rec.analyze(NOTE)
    assert name.type is EntityType.NAME
    assert name.text == "Alma Quimby"  # first + last merge into one span
    assert geo.text == "4050 Mossbank Blvd, Cedar Vale, OH 86484"  # state keeps the address whole


def test_explicit_label_map_wins():
    pipe = FakePipeline([item("PER", 3, 14)])
    rec = NerRecognizer(pipeline=pipe, label_map={"PER": EntityType.NAME})
    assert [e.text for e in rec.analyze(NOTE)] == ["Alma Quimby"]


def find(text, snippet, group="PATIENT"):
    start = text.index(snippet)
    return item(group, start, start + len(snippet))


def test_line_start_word_recovered_when_the_line_re_earns_it():
    # Tokenizer glue hides a line's first word from the model: the full-text
    # pass sees only the surname, the line on its own yields the whole name.
    line = "Tamsin Underhill reports pain."
    text = f"Connection stable.{chr(10)}{line}"
    pipe = MappingPipeline(
        {text: [find(text, "Underhill")], line: [find(line, "Tamsin Underhill")]}
    )
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.text == "Tamsin Underhill"


def test_line_start_word_left_alone_when_the_model_does_not_label_it():
    line = "Per Underhill, no change."
    text = f"Plan{chr(10)}{line}"
    pipe = MappingPipeline({text: [find(text, "Underhill")], line: [find(line, "Underhill")]})
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.text == "Underhill"


def test_field_label_before_a_span_is_never_rechecked():
    line = "Patient: Underhill"
    text = f"Note{chr(10)}{line}"
    pipe = MappingPipeline({text: [find(text, "Underhill")], line: [find(line, "Patient")]})
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.text == "Underhill"
    assert line not in pipe.calls


def test_house_number_at_line_start_recovered():
    line = "8024 Kestrel Ln, Quarry Bend, OH 48132"
    text = f"Sincerely,{chr(10)}{line}"
    pipe = MappingPipeline(
        {text: [find(text, line[5:], "LOC")], line: [find(line, line, "LOC")]}
    )
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.type is EntityType.GEO_SUBDIVISION
    assert entity.text == line


@pytest.mark.parametrize(
    ("address", "left", "right"),
    [
        ("765 Liberty St W, Gloster, MS 39638", "765 Liberty St", "Gloster, MS 39638"),
        ("99 State Rte 103, Westford, VT 05494", "99 State Rte", "Westford, VT 05494"),
        ("298 W Co Hwy 30A, Fort Lauderdale, FL 33312", "298 W", "Fort Lauderdale, FL 33312"),
    ],
)
def test_street_address_parts_join_across_short_skipped_tokens(address, left, right):
    text = f"Home address: {address} on file"
    pipe = FakePipeline([find(text, left, "LOC"), find(text, right, "LOC")])
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.text == address


def test_places_without_a_house_number_do_not_join_across_words():
    text = "Moved from Dayton to Akron last year."
    pipe = FakePipeline([find(text, "Dayton", "LOC"), find(text, "Akron", "LOC")])
    assert [e.text for e in NerRecognizer(pipeline=pipe).analyze(text)] == ["Dayton", "Akron"]


def test_address_parts_do_not_join_across_a_sentence():
    text = "Lives at 12 Elm St. In Akron since May."
    pipe = FakePipeline([find(text, "12 Elm St", "LOC"), find(text, "Akron", "LOC")])
    assert [e.text for e in NerRecognizer(pipeline=pipe).analyze(text)] == ["12 Elm St", "Akron"]


def test_closing_initial_keeps_its_period():
    text = "I am referring Spencer G. for review."
    pipe = FakePipeline([find(text, "Spencer G")])
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.text == "Spencer G."


def test_sentence_period_after_a_full_name_is_not_taken():
    text = "Seen by Ann Cole."
    pipe = FakePipeline([find(text, "Ann Cole")])
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.text == "Ann Cole"


def test_all_caps_name_recovered_by_letter_case_recheck():
    text = "History: TIMMY KIJOWSKI has had pain."
    repaired = "History: Timmy Kijowski has had pain."
    pipe = MappingPipeline(
        {text: [find(text, "KIJOWSKI")], repaired: [find(repaired, "Timmy Kijowski")]}
    )
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.text == "TIMMY KIJOWSKI"


def test_all_caps_name_found_from_nothing_needs_two_repaired_words():
    text = "Validated by SYMPHONI CICALO today."
    repaired = "Validated by Symphoni Cicalo today."
    pipe = MappingPipeline({repaired: [find(repaired, "Symphoni Cicalo")]})
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.text == "SYMPHONI CICALO"


def test_lone_capitalized_abbreviation_is_not_a_name():
    text = "Transported back to the ICU in stable condition."
    repaired = "Transported back to the Icu in stable condition."
    pipe = MappingPipeline({repaired: [find(repaired, "Icu")]})
    assert NerRecognizer(pipeline=pipe).analyze(text) == []


def test_lowercase_full_name_recovers_its_first_name():
    text = "I am referring mio olison for review."
    repaired = "I am referring Mio Olison for review."
    pipe = MappingPipeline(
        {text: [find(text, "olison")], repaired: [find(repaired, "Mio Olison")]}
    )
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.text == "mio olison"


def test_letter_case_recheck_can_be_switched_off():
    text = "History: TIMMY KIJOWSKI has had pain."
    pipe = MappingPipeline({text: [find(text, "KIJOWSKI")]})
    [entity] = NerRecognizer(pipeline=pipe, case_recheck=False).analyze(text)
    assert entity.text == "KIJOWSKI"
    assert pipe.calls == [text]
