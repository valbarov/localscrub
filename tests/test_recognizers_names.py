import pytest

from localscrub.analyzer import scrub
from localscrub.entities import EntityType
from localscrub.recognizers.names import LabeledNameRecognizer


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Patient: thora mcnell", "thora mcnell"),
        ("Patient: MARISA FATLA", "MARISA FATLA"),
        ("Patient name: Evert Crofut", "Evert Crofut"),
        ("Patient: Hutton D.", "Hutton D."),
        ("Referring clinician: L. Gilde, MD", "L. Gilde"),
        ("Validated by: SYMPHONI CICALO (laboratory)", "SYMPHONI CICALO"),
        ("Electronically signed by: Jager Grbic", "Jager Grbic"),
        ("  Emergency contact: Ana Maria Lopez", "Ana Maria Lopez"),
        # a courtesy title is skipped and stays outside the span
        ("Provider: Dr. Robert Taylor, MD", "Robert Taylor"),
        ("Provider: Dr Robert Taylor", "Robert Taylor"),
        ("Patient: Mr. John Smith", "John Smith"),
        ("Patient: MRS. ALMA QUIMBY", "ALMA QUIMBY"),
        ("patient: ms alma quimby", "alma quimby"),
        ("Patient: Miss Ann Cole", "Ann Cole"),
        ("Attending physician: Dr.Robert Taylor", "Robert Taylor"),
        ("Provider: Prof. Ana Maria Lopez", "Ana Maria Lopez"),
        ("Patient: Mr. Quimby, Alma", "Quimby, Alma"),
        ("Patient: Drew Carey", "Drew Carey"),  # "Dr" inside a name is no title
        ("Patient: Missy Cole", "Missy Cole"),
    ],
)
def test_labeled_name_fields(line, expected):
    text = f"DISCHARGE SUMMARY{chr(10)}{line}{chr(10)}MRN: 4859302"
    [entity] = LabeledNameRecognizer().analyze(text)
    assert entity.type is EntityType.NAME
    assert entity.text == expected
    assert entity.confidence == pytest.approx(0.60)  # escalation band, never asserted


@pytest.mark.parametrize(
    "line",
    [
        "Patient: stable overnight",  # status words
        "Patient: alert and oriented",
        "Patient: reports chest pain since Monday",  # more than a name
        "Clinician: Emergency Medicine",  # a service, not a person
        "Referring clinician: attending endocrinologist",
        "Patient: Female",  # one word, and not a name
        "Patient: John smith",  # inconsistent letter case
        "The patient: Ann Cole",  # label must start the line
        "Patient Ann Cole was seen",  # no field separator
        "Provider: Dr.",  # a title with no name
        "Provider: Dr. Emergency Medicine",  # a title before a service
        "Provider: Dr. on-call",
        "Patient: Mr. John smith",  # inconsistent letter case after a title
        "Patient: Mr. Taylor is a 45-year-old man",  # more than a name
        "Name: MS Contin",  # a drug under a bare Name: label, not Ms + surname
    ],
)
def test_field_values_that_are_not_names(line):
    assert LabeledNameRecognizer().analyze(f"Note{chr(10)}{line}{chr(10)}Plan: rest") == []


@pytest.mark.parametrize("line", ["Provider: Dr. Taylor", "Provider: Dr. O'Brien, MD"])
def test_single_surname_after_a_title_keeps_the_single_word_confidence(line):
    [entity] = LabeledNameRecognizer().analyze(f"Note{chr(10)}{line}{chr(10)}Plan: rest")
    assert entity.text in {"Taylor", "O'Brien"}
    assert entity.confidence == pytest.approx(0.45)


def test_title_stays_in_the_output_and_the_name_is_redacted():
    result = scrub("Provider: Dr. Robert Taylor, MD\nPlan: rest")
    assert "Robert Taylor" not in result.redacted
    assert result.redacted.startswith("Provider: Dr. ")
    assert result.redacted.splitlines()[0].endswith(", MD")
    assert result.escalated


def test_labeled_name_is_redacted_and_escalated_by_default():
    result = scrub("Patient: thora mcnell\nPlan: rest")
    assert "thora mcnell" not in result.redacted
    assert result.escalated
