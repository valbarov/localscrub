import contextlib
import os
import re
import socket

import pytest

from localscrub.analyzer import scrub
from localscrub.entities import EntityType, Stage
from localscrub.recognizers import NerBackend, NerRecognizer, default_recognizers
from localscrub.recognizers import ner as ner_module
from localscrub.recognizers.ner import (
    DEFAULT_NER_MODEL,
    DEFAULT_NER_REVISION,
    I2B2_LABEL_MAP,
    OPENMED_LABEL_MAP,
    OPENMED_NER_MODEL,
    OPENMED_NER_REVISION,
    ModelNotCachedError,
    _byte_spans,
    _is_complete,
    _window_budget,
    _windows,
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
        tmp_path / "onnx" / f"obi--deid_roberta_i2b2--{DEFAULT_NER_REVISION}-int8"
    )


def test_onnx_cache_dir_depends_on_the_revision(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALSCRUB_CACHE", str(tmp_path))
    old = onnx_cache_dir(DEFAULT_NER_MODEL, "a" * 40)
    new = onnx_cache_dir(DEFAULT_NER_MODEL, "b" * 40)
    assert old != new
    assert "a" * 40 in old.name and "b" * 40 in new.name
    pinned = onnx_cache_dir(DEFAULT_NER_MODEL, DEFAULT_NER_REVISION)
    assert onnx_cache_dir(DEFAULT_NER_MODEL) == pinned
    assert onnx_cache_dir("acme/ner").name == "acme--ner--main-int8"
    assert onnx_cache_dir("acme/ner", "refs/pr/1").name == "acme--ner--refs--pr--1-int8"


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
    pipe = MappingPipeline({text: [find(text, line[5:], "LOC")], line: [find(line, line, "LOC")]})
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.type is EntityType.GEO_SUBDIVISION
    assert entity.text == line


class TokenLabels:
    """Fake per-token labels: what the model said about each token of an input,
    before the pipeline grouped tokens into words."""

    def __init__(self, by_text):
        self.by_text = by_text  # a dict, or a function of the input
        self.calls = []

    def __call__(self, text):
        self.calls.append(text)
        if callable(self.by_text):
            return self.by_text(text)
        return self.by_text.get(text, [])


def token(text, start, piece, label, score=0.97):
    assert text[start : start + len(piece)] == piece
    return {"entity": label, "start": start, "end": start + len(piece), "score": score}


LONE_LINE = "Alma Yarrow tolerated the procedure well."
TWO_LINES = f"Symptoms resolved.{chr(10)}{LONE_LINE}"
ALMA = TWO_LINES.index("Alma")


def surname_only_pipeline(score=0.99):
    """The grouping lost "Alma" in the note, and the lone line is too little
    context for the model to label it again."""
    in_note = {**find(TWO_LINES, "Yarrow"), "score": score}
    return MappingPipeline({TWO_LINES: [in_note], LONE_LINE: [find(LONE_LINE, "Yarrow")]})


@pytest.mark.parametrize("label", ["B-PATIENT", "I-PATIENT", "U-PATIENT", "L-STAFF", "PATIENT"])
def test_line_start_word_recovered_from_token_labels_when_the_lone_line_is_silent(label):
    # The model did label "Alma" in the note; only the word grouping dropped it.
    pipe = surname_only_pipeline()
    labels = TokenLabels(
        {
            TWO_LINES: [
                token(TWO_LINES, ALMA, "Al", label, 0.96),
                token(TWO_LINES, ALMA + 2, "ma", "I-PATIENT", 0.58),
                token(TWO_LINES, ALMA + 5, "Yarrow", "L-PATIENT"),
            ]
        }
    )
    [entity] = NerRecognizer(pipeline=pipe, token_labels=labels).analyze(TWO_LINES)
    assert entity.text == "Alma Yarrow"
    assert entity.confidence == pytest.approx(0.95)  # the first-pass span's, capped
    assert pipe.calls == [TWO_LINES, LONE_LINE]  # the lone line is tried first
    assert labels.calls == [TWO_LINES]


def test_token_labels_are_not_read_when_the_lone_line_labels_the_word():
    pipe = MappingPipeline(
        {TWO_LINES: [find(TWO_LINES, "Yarrow")], LONE_LINE: [find(LONE_LINE, "Alma Yarrow")]}
    )
    labels = TokenLabels({})
    [entity] = NerRecognizer(pipeline=pipe, token_labels=labels).analyze(TWO_LINES)
    assert entity.text == "Alma Yarrow"
    assert labels.calls == []


@pytest.mark.parametrize(
    "tokens",
    [
        [],  # the model did not label the word
        [token(TWO_LINES, ALMA, "Al", "B-LOC")],  # another type than the span's
        [token(TWO_LINES, ALMA, "Al", "B-DATE")],  # a label the recognizer does not map
        [token(TWO_LINES, ALMA + 2, "ma", "I-PATIENT")],  # not the word's first token
    ],
)
def test_line_start_word_left_alone_when_its_first_token_is_not_the_spans_type(tokens):
    labels = TokenLabels({TWO_LINES: tokens})
    rec = NerRecognizer(pipeline=surname_only_pipeline(), token_labels=labels)
    [entity] = rec.analyze(TWO_LINES)
    assert entity.text == "Yarrow"
    assert labels.calls == [TWO_LINES]


def test_field_label_is_not_looked_up_in_token_labels():
    line = "Patient: Underhill"
    text = f"Note{chr(10)}{line}"
    pipe = MappingPipeline({text: [find(text, "Underhill")]})
    labels = TokenLabels({text: [token(text, 5, "Patient", "B-PATIENT")]})
    [entity] = NerRecognizer(pipeline=pipe, token_labels=labels).analyze(text)
    assert entity.text == "Underhill"
    assert labels.calls == []


def test_token_labels_are_read_from_the_window_that_holds_the_word():
    text = f"{DENSE}{chr(10)}{LONE_LINE}"

    labels = TokenLabels(lambda window: [token(window, window.index("Alma"), "Al", "B-PATIENT")])
    pipe = TruncatingPipeline(["Yarrow"], limit=60)
    entities = windowed(pipe, token_labels=labels).analyze(text)
    assert [e.text for e in entities] == ["Alma Yarrow"]
    [window] = labels.calls
    assert window != text and window.endswith(LONE_LINE)
    assert len(fake_spans(window)) <= 60


def test_line_start_extension_keeps_the_first_pass_confidence():
    # The lone line labels "Alma" at 0.39. Joined at the weaker score, the whole
    # name would fall under the 0.4 floor and the 0.99 surname would leak too.
    weak_first_name = {**find(LONE_LINE, "Alma"), "score": 0.39}
    pipe = MappingPipeline({TWO_LINES: [find(TWO_LINES, "Yarrow")], LONE_LINE: [weak_first_name]})
    rec = NerRecognizer(pipeline=pipe)
    [entity] = rec.analyze(TWO_LINES)
    assert entity.text == "Alma Yarrow"
    assert entity.confidence == pytest.approx(0.95)
    result = scrub(TWO_LINES, recognizers=(*default_recognizers(), rec))
    assert "Alma" not in result.redacted and "Yarrow" not in result.redacted


def test_line_start_extension_does_not_raise_a_weak_first_pass_span():
    # The other direction: a surname the first pass scored 0.6 stays in the
    # escalation band, however sure the re-check is of the first name.
    pipe = surname_only_pipeline(score=0.6)
    labels = TokenLabels({TWO_LINES: [token(TWO_LINES, ALMA, "Al", "B-PATIENT", 0.99)]})
    [entity] = NerRecognizer(pipeline=pipe, token_labels=labels).analyze(TWO_LINES)
    assert entity.text == "Alma Yarrow"
    assert entity.confidence == pytest.approx(0.6)


def test_only_a_loaded_pipeline_supplies_token_labels(hub):
    assert NerRecognizer(pipeline=FakePipeline([]))._token_labels is None
    hub.put(DEFAULT_NER_MODEL, DEFAULT_NER_REVISION)
    assert NerRecognizer()._token_labels is not None


def test_pipeline_token_labels_turn_the_word_grouping_off():
    class Pipeline:
        def __call__(self, text, **kwargs):
            self.seen = (text, kwargs)
            return iter([{"entity": "B-PATIENT", "start": 0, "end": 2, "score": 0.9}])

    pipe = Pipeline()
    [labeled] = ner_module._pipeline_token_labels(pipe)("Alma")
    assert labeled["entity"] == "B-PATIENT"
    assert pipe.seen == ("Alma", {"aggregation_strategy": "none"})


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
    pipe = MappingPipeline({text: [find(text, "olison")], repaired: [find(repaired, "Mio Olison")]})
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.text == "mio olison"


def test_letter_case_recheck_can_be_switched_off():
    text = "History: TIMMY KIJOWSKI has had pain."
    pipe = MappingPipeline({text: [find(text, "KIJOWSKI")]})
    [entity] = NerRecognizer(pipeline=pipe, case_recheck=False).analyze(text)
    assert entity.text == "KIJOWSKI"
    assert pipe.calls == [text]


# --- token windows: the real pipeline silently drops input past the model limit ---


def fake_spans(text):
    """Fake subword tokenizer: words cut into 3-character pieces, punctuation alone."""
    return [m.span() for m in re.finditer(r"\w{1,3}|[^\w\s]", text)]


class TruncatingPipeline:
    """Labels known names, but like the real pipeline sees only the first
    ``limit`` tokens of its input; a name cut by that edge comes back
    clipped, the way a model labels the half of a name it saw."""

    def __init__(self, names, limit, group="PATIENT"):
        self.names = names
        self.limit = limit
        self.group = group
        self.calls = []

    def __call__(self, text):
        self.calls.append(text)
        spans = fake_spans(text)
        visible = spans[self.limit - 1][1] if len(spans) > self.limit else len(text)
        found = []
        for name in self.names:
            for match in re.finditer(re.escape(name), text):
                if match.start() < visible:
                    found.append(item(self.group, match.start(), min(match.end(), visible)))
        return found

    def longest_input(self):
        return max(len(fake_spans(text)) for text in self.calls)


DENSE = "Na=139;K=4.1;Cl=101;HCO3=24;BUN=18;Cr=0.9;Glu=104;" * 12  # ~400 fake tokens


def windowed(pipe, max_tokens=60, **kwargs):
    return NerRecognizer(pipeline=pipe, token_spans=fake_spans, max_tokens=max_tokens, **kwargs)


def test_fake_pipeline_truncates_like_the_real_one():
    # the bug being fixed: one call on dense text never sees its end
    text = DENSE + " Reviewed with Alma Quimby today."
    pipe = TruncatingPipeline(["Alma Quimby"], limit=80)
    assert windowed(pipe, max_tokens=10**9).analyze(text) == []


def test_name_at_the_end_of_dense_text_is_found():
    text = DENSE + " Reviewed with Alma Quimby today."
    pipe = TruncatingPipeline(["Alma Quimby"], limit=80)
    [entity] = windowed(pipe).analyze(text)
    assert entity.text == "Alma Quimby"
    assert text[entity.start : entity.end] == "Alma Quimby"
    assert len(pipe.calls) > 1
    assert pipe.longest_input() <= 60  # no window is ever truncated


@pytest.mark.parametrize("pad", range(40, 64))
def test_name_across_a_window_edge_is_found_once_and_whole(pad):
    text = "ab " * pad + "Alma Quimby " + "ab " * 120
    start = text.index("Alma Quimby")
    pipe = TruncatingPipeline(["Alma Quimby"], limit=80)
    entities = windowed(pipe).analyze(text)
    assert [(e.text, e.start, e.end) for e in entities] == [("Alma Quimby", start, start + 11)]


def test_some_pad_really_cuts_the_name_at_a_window_edge():
    # guards the parametrized test above: the name must straddle a cut
    cuts = set()
    for pad in range(40, 64):
        text = "ab " * pad + "Alma Quimby " + "ab " * 120
        start = text.index("Alma Quimby")
        first_offset, first_window = _windows(text, fake_spans(text), 60)[0]
        cuts.add(first_offset + len(first_window) < start + len("Alma Quimby"))
    assert cuts == {True, False}


def test_long_unbroken_token_is_covered():
    blob = "Zx9Kq7" * 100  # 600 characters, no space: 200 fake tokens
    text = f"Pt Alma Quimby, key {blob} signed by Rex Ames."
    pipe = TruncatingPipeline(["Alma Quimby", "Rex Ames"], limit=80)
    entities = windowed(pipe).analyze(text)
    assert [e.text for e in entities] == ["Alma Quimby", "Rex Ames"]
    assert all(text[e.start : e.end] == e.text for e in entities)
    assert pipe.longest_input() <= 60


def test_windows_cover_every_character_within_the_budget():
    text = "Zx9Kq7" * 100 + " " + DENSE
    spans = fake_spans(text)
    windows = _windows(text, spans, 60)
    assert windows[0][0] == 0
    assert windows[-1][0] + len(windows[-1][1]) == len(text)
    for (offset, window), (next_offset, _) in zip(windows, windows[1:], strict=False):
        assert next_offset < offset + len(window)  # overlap, no gap
        assert text[offset : offset + len(window)] == window
    assert max(len(fake_spans(window)) for _, window in windows) <= 60


def test_short_text_is_one_window_and_one_call():
    text = "Reviewed with Alma Quimby today at 4050 Mossbank Blvd."  # 54 bytes
    pipe = TruncatingPipeline(["Alma Quimby"], limit=80)
    [entity] = windowed(pipe).analyze(text)
    assert entity.text == "Alma Quimby"
    assert pipe.calls == [text]
    # over the budget in bytes but not in tokens: tokenized once, still one call
    text = "Reviewed with Alma Quimby today, " + "ab " * 30
    pipe = TruncatingPipeline(["Alma Quimby"], limit=80)
    [entity] = windowed(pipe, max_tokens=60).analyze(text)
    assert pipe.calls == [text]


def test_dense_line_letter_case_recheck_is_windowed():
    # the re-checks run the pipeline on whole lines, which can be dense too
    text = "History: " + DENSE + " TIMMY KIJOWSKI has had pain."
    pipe = TruncatingPipeline(["Timmy Kijowski"], limit=80)
    [entity] = windowed(pipe).analyze(text)
    assert entity.text == "TIMMY KIJOWSKI"
    assert pipe.longest_input() <= 60


class FakeTokenizer:
    is_fast = True

    def __init__(self, model_max_length):
        self.model_max_length = model_max_length

    def num_special_tokens_to_add(self):
        return 2

    def __call__(self, text, **kwargs):
        assert kwargs["return_offsets_mapping"] and not kwargs["add_special_tokens"]
        return {"offset_mapping": fake_spans(text)}


def test_window_budget_read_from_the_pipelines_tokenizer_and_model():
    class Config:
        max_position_embeddings = 514  # RoBERTa: 512 usable positions

    class Model:
        config = Config()

    pipe = TruncatingPipeline(["Alma Quimby"], limit=80)
    pipe.tokenizer = FakeTokenizer(model_max_length=96)
    assert _window_budget(pipe) == 96 - 2 - 16
    pipe.model = Model()
    pipe.tokenizer = FakeTokenizer(model_max_length=int(1e30))  # "no limit" placeholder
    assert _window_budget(pipe) == 512 - 2 - 16
    assert _window_budget(FakePipeline([])) == 512 - 2 - 16


def test_pipeline_tokenizer_drives_the_windows():
    text = DENSE + " Reviewed with Alma Quimby today."
    pipe = TruncatingPipeline(["Alma Quimby"], limit=80)
    pipe.tokenizer = FakeTokenizer(model_max_length=80)
    [entity] = NerRecognizer(pipeline=pipe).analyze(text)
    assert entity.text == "Alma Quimby"
    assert pipe.longest_input() <= 80 - 2 - 16


def test_no_tokenizer_falls_back_to_counting_bytes():
    assert len(_byte_spans("ab")) == 2
    assert len(_byte_spans("é")) == 2  # never fewer "tokens" than a byte-level BPE
    with pytest.raises(ValueError):
        NerRecognizer(pipeline=FakePipeline([]), max_tokens=0)


# --- model loading: pinned revisions, cache first, no network unless missing ---


class FakeHub:
    """Stands in for the Hugging Face cache, the download, and the model builders.

    ``cached`` maps (model, revision) to a snapshot folder; a download puts
    the model there. Nothing here imports transformers or huggingface_hub.
    """

    def __init__(self, monkeypatch, root):
        self.root = root
        self.cached = {}
        self.lookups = []
        self.downloads = []
        self.built = []
        self.exports = []
        self.telemetry_off = 0
        monkeypatch.setattr(ner_module, "_require", lambda extra, *modules: None)
        monkeypatch.setattr(ner_module, "_cached_snapshot", self.cached_snapshot)
        monkeypatch.setattr(ner_module, "_download_snapshot", self.download)
        monkeypatch.setattr(ner_module, "_hub_telemetry_off", self.no_telemetry)
        monkeypatch.setattr(ner_module, "_torch_pipeline", self.build)
        monkeypatch.setattr(ner_module, "_onnx_pipeline", self.build)
        monkeypatch.setattr(ner_module, "_export_onnx_int8", self.export)
        monkeypatch.setenv("LOCALSCRUB_CACHE", str(root / "localscrub"))
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_ENDPOINT"):
            monkeypatch.delenv(name, raising=False)

    def snapshot(self, model, commit):
        folder = self.root / "hub" / model.replace("/", "--") / "snapshots" / commit
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def put(self, model, revision, commit=None):
        self.cached[(model, revision)] = self.snapshot(model, commit or revision or "c" * 40)

    def cached_snapshot(self, model, revision):
        self.lookups.append((model, revision))
        return self.cached.get((model, revision))

    @contextlib.contextmanager
    def no_telemetry(self):
        self.telemetry_off += 1
        yield

    def download(self, model, revision):
        assert self.telemetry_off == 1, "downloads run with Hub telemetry off"
        self.downloads.append((model, revision))
        self.put(model, revision, commit="d" * 40)
        return self.cached[(model, revision)]

    def build(self, folder):
        self.built.append(folder)
        return FakePipeline([])

    def export(self, source, out):
        self.exports.append((source, out))
        out.mkdir(parents=True)


@pytest.fixture
def hub(monkeypatch, tmp_path):
    return FakeHub(monkeypatch, tmp_path)


def test_default_model_loads_its_pinned_revision_from_the_cache(hub):
    hub.put(DEFAULT_NER_MODEL, DEFAULT_NER_REVISION)
    notices = []
    NerRecognizer(notify=notices.append)
    assert hub.lookups == [(DEFAULT_NER_MODEL, DEFAULT_NER_REVISION)]
    assert hub.built == [hub.cached[(DEFAULT_NER_MODEL, DEFAULT_NER_REVISION)]]
    assert hub.downloads == [] and notices == []  # cached: no online call, no notice


def test_pins_are_full_commit_hashes():
    for revision in (DEFAULT_NER_REVISION, OPENMED_NER_REVISION):
        assert re.fullmatch(r"[0-9a-f]{40}", revision)


def test_documented_openmed_model_is_pinned_too(hub):
    hub.put(OPENMED_NER_MODEL, OPENMED_NER_REVISION)
    NerRecognizer(OPENMED_NER_MODEL)
    assert hub.lookups == [(OPENMED_NER_MODEL, OPENMED_NER_REVISION)]


def test_custom_model_without_revision_follows_main(hub):
    hub.put("acme/ner", None)
    NerRecognizer("acme/ner")
    assert hub.lookups == [("acme/ner", None)]


def test_custom_model_with_revision_and_revision_overriding_the_pin(hub):
    hub.put("acme/ner", "e" * 40)
    hub.put(DEFAULT_NER_MODEL, "f" * 40)
    NerRecognizer("acme/ner", revision="e" * 40)
    NerRecognizer(revision="f" * 40)
    assert hub.lookups == [("acme/ner", "e" * 40), (DEFAULT_NER_MODEL, "f" * 40)]
    assert hub.downloads == []


def test_missing_model_offline_is_a_clear_error(hub):
    with pytest.raises(ModelNotCachedError) as caught:
        NerRecognizer(offline=True, notify=pytest.fail)
    message = str(caught.value)
    assert DEFAULT_NER_MODEL in message and DEFAULT_NER_REVISION[:12] in message
    assert "offline" in message.lower()
    assert str(hub.root) not in message and "\\" not in message  # no paths
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert hub.downloads == []


def test_hf_hub_offline_env_also_stops_the_download(hub, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ModelNotCachedError):
        NerRecognizer("acme/ner", notify=pytest.fail)
    assert hub.downloads == []


def test_missing_model_online_downloads_once_with_one_notice(hub):
    notices = []
    NerRecognizer("acme/ner", revision="e" * 40, notify=notices.append)
    assert hub.downloads == [("acme/ner", "e" * 40)]
    assert hub.telemetry_off == 1
    [notice] = notices
    assert "acme/ner" in notice and "eeeeeeeeeeee" in notice
    assert "https://huggingface.co" in notice
    assert hub.built == [hub.cached[("acme/ner", "e" * 40)]]


def test_unpinned_download_notice_says_main(hub, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.example.org/")
    notices = []
    NerRecognizer("acme/ner", notify=notices.append)
    [notice] = notices
    assert "main branch" in notice and "https://hf-mirror.example.org" in notice


def test_local_folder_skips_the_cache_and_takes_no_revision(hub, tmp_path):
    NerRecognizer(str(tmp_path))
    assert hub.lookups == [] and hub.built == [tmp_path]
    with pytest.raises(ValueError, match="local folder"):
        NerRecognizer(str(tmp_path), revision="a" * 40)


def test_onnx_export_comes_from_the_pinned_snapshot_and_names_its_commit(hub):
    hub.put(DEFAULT_NER_MODEL, DEFAULT_NER_REVISION)
    notices = []
    NerRecognizer(backend="onnx", notify=notices.append)
    [(source, out)] = hub.exports
    assert source == hub.cached[(DEFAULT_NER_MODEL, DEFAULT_NER_REVISION)]
    assert out == onnx_cache_dir(DEFAULT_NER_MODEL, DEFAULT_NER_REVISION)
    assert hub.built == [out]
    [notice] = notices
    assert "int8 ONNX" in notice and "no network" in notice
    # second run: the export is reused, nothing is exported or downloaded again
    NerRecognizer(backend="onnx", notify=pytest.fail)
    assert len(hub.exports) == 1 and hub.downloads == []


def test_onnx_export_of_an_unpinned_model_is_named_after_the_cached_commit(hub):
    hub.put("acme/ner", None, commit="9" * 40)
    NerRecognizer("acme/ner", backend="onnx", notify=lambda message: None)
    [(_, out)] = hub.exports
    assert out == onnx_cache_dir("acme/ner", "9" * 40)


def test_changed_pin_does_not_reuse_an_old_export(hub):
    hub.put(DEFAULT_NER_MODEL, DEFAULT_NER_REVISION)
    hub.put(DEFAULT_NER_MODEL, "b" * 40)
    NerRecognizer(backend="onnx", notify=lambda message: None)
    NerRecognizer(backend="onnx", revision="b" * 40, notify=lambda message: None)
    assert [out for _, out in hub.exports] == [
        onnx_cache_dir(DEFAULT_NER_MODEL, DEFAULT_NER_REVISION),
        onnx_cache_dir(DEFAULT_NER_MODEL, "b" * 40),
    ]


def test_onnx_missing_model_offline_is_a_clear_error(hub):
    with pytest.raises(ModelNotCachedError):
        NerRecognizer(backend="onnx", offline=True, notify=pytest.fail)
    assert hub.exports == [] and hub.downloads == []


def test_snapshot_completeness(tmp_path):
    assert not _is_complete(tmp_path)
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert not _is_complete(tmp_path)  # no weights: download again
    (tmp_path / "model.safetensors").write_bytes(b"")
    assert _is_complete(tmp_path)


REAL_MODEL_TESTS = os.environ.get("LOCALSCRUB_REAL_MODEL_TESTS") == "1"


@pytest.mark.real_model
@pytest.mark.skipif(
    not REAL_MODEL_TESTS,
    reason="opt-in: set LOCALSCRUB_REAL_MODEL_TESTS=1 with the default model in the HF cache",
)
def test_cached_default_model_loads_with_zero_connection_attempts(monkeypatch):
    pytest.importorskip("transformers")
    if ner_module._cached_snapshot(DEFAULT_NER_MODEL, DEFAULT_NER_REVISION) is None:
        pytest.skip(f"{DEFAULT_NER_MODEL}@{DEFAULT_NER_REVISION} is not in the local HF cache")
    attempts = []

    def blocked(*args, **kwargs):
        attempts.append(args[:3])
        raise OSError("network blocked by the test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    notices = []
    rec = NerRecognizer(notify=notices.append)
    assert attempts == [] and notices == []
    assert EntityType.NAME in {e.type for e in rec.analyze(NOTE)}
