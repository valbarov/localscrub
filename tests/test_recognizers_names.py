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
    ],
)
def test_field_values_that_are_not_names(line):
    assert LabeledNameRecognizer().analyze(f"Note{chr(10)}{line}{chr(10)}Plan: rest") == []


def test_labeled_name_is_redacted_and_escalated_by_default():
    result = scrub("Patient: thora mcnell\nPlan: rest")
    assert "thora mcnell" not in result.redacted
    assert result.escalated
