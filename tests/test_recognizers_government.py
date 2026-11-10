import pytest

from localscrub.entities import EntityType
from localscrub.recognizers.government import SsnRecognizer


def test_dashed_ssn_detected():
    [entity] = SsnRecognizer().analyze("patient ssn 123-45-6789 on file")
    assert entity.type is EntityType.SSN
    assert entity.text == "123-45-6789"
    assert entity.confidence == pytest.approx(1.0)  # 0.85 + context boost, capped


def test_dashed_ssn_without_context_still_strong():
    [entity] = SsnRecognizer().analyze("value 123-45-6789 noted")
    assert entity.confidence == pytest.approx(0.85)


@pytest.mark.parametrize(
    "text",
    [
        "000-45-6789",  # area 000
        "666-45-6789",  # area 666
        "923-45-6789",  # area 9xx
        "123-00-6789",  # group 00
        "123-45-0000",  # serial 0000
    ],
)
def test_structurally_invalid_ssn_rejected(text):
    assert SsnRecognizer().analyze(f"value {text} here") == []


@pytest.mark.parametrize(
    "value",
    [
        "666-20-0263",  # placeholder-range area, dashed
        "965 14 8453",  # 9xx area, spaced
        "000663940",  # area 000, bare
        "123-45-6789",  # valid
    ],
)
@pytest.mark.parametrize("label", ["SSN: ", "ssn ", "SSN#", "Social Security Number: ", "SSN is "])
def test_directly_labeled_ssn_accepted_whatever_its_structure(label, value):
    """The label is the evidence: an 'SSN: ...' value must never stay in the text."""
    [entity] = SsnRecognizer().analyze(f"Referral\n{label}{value}\nPatient: x")
    assert entity.type is EntityType.SSN
    assert entity.text == value
    assert entity.confidence >= 0.95


def test_labeled_ssn_does_not_swallow_a_longer_number():
    assert SsnRecognizer().analyze("SSN: 1234567890") == []


def test_bare_nine_digits_is_noise_floor():
    [entity] = SsnRecognizer().analyze("ref 123456789 end")
    assert entity.confidence == pytest.approx(0.30)


def test_bare_nine_digits_with_context_reaches_escalation_band():
    [entity] = SsnRecognizer().analyze("ssn on file, ref 123456789")
    assert entity.confidence == pytest.approx(0.50)


def test_ten_digit_run_not_matched():
    assert SsnRecognizer().analyze("num 1234567890 end") == []
