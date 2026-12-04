import pytest

from localscrub.analyzer import scrub
from localscrub.entities import EntityType
from localscrub.recognizers.medical import (
    AccessionIdRecognizer,
    HealthPlanIdRecognizer,
    LicenseNumberRecognizer,
    MrnRecognizer,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("MRN: 4859302 admitted", "4859302"),
        ("medical record number 88-JK-4421 on", "88-JK-4421"),
        ("Record # A99871 closed", "A99871"),
        ("mrn#00-4417-B", "00-4417-B"),
        ("MRN: 066 889 980\nReporting", "066 889 980"),
        ("MRN: 095919/71\nClinical", "095919/71"),
        ("The patient's MRN is 31207745.", "31207745"),
        ("MRN/patient identifier: 4410238", "4410238"),
        ("Patient identifier/MRN: 771204/19", "771204/19"),
    ],
)
def test_mrn_labeled_forms(text, expected):
    [entity] = MrnRecognizer().analyze(text)
    assert entity.type is EntityType.MRN
    assert entity.text == expected
    assert entity.confidence == 0.90


def test_unlabeled_number_not_an_mrn():
    assert MrnRecognizer().analyze("value 4859302 alone") == []


def test_mrn_label_without_digits_not_matched():
    assert MrnRecognizer().analyze("the medical record number follows") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("member ID: ZGP-4482017 active", "ZGP-4482017"),
        ("policy number 900-44-XA1", "900-44-XA1"),
        ("Subscriber # 77120-K", "77120-K"),
    ],
)
def test_health_plan_labeled_forms(text, expected):
    [entity] = HealthPlanIdRecognizer().analyze(text)
    assert entity.type is EntityType.HEALTH_PLAN_ID
    assert entity.text == expected


@pytest.mark.parametrize(
    ("recognizer", "text", "expected"),
    [
        # longer than the usual maximum: taken whole, never cut
        (MrnRecognizer(), "MRN: 1234567890123456 seen", "1234567890123456"),
        (MrnRecognizer(), "MRN: AB-0000-1111-2222-33", "AB-0000-1111-2222-33"),
        (MrnRecognizer(), "MRN: 123456789012/34 seen", "123456789012/34"),
        (MrnRecognizer(), "MRN: A1234/56 seen", "A1234/56"),
        (MrnRecognizer(), "MRN: 095919/71/3.", "095919/71/3"),
        (LicenseNumberRecognizer(), "NPI 99887766554433221100", "99887766554433221100"),
        (HealthPlanIdRecognizer(), "member ID: ZZQ-000111222333444555", "ZZQ-000111222333444555"),
        (AccessionIdRecognizer(), "Accession #: S-12-34-56-78 recv", "S-12-34-56-78"),
        (AccessionIdRecognizer(), "Specimen # SP99-00011122233344455", "SP99-00011122233344455"),
        # at the old limits: unchanged
        (MrnRecognizer(), "MRN: 12345", "12345"),
        (MrnRecognizer(), "MRN: 123456789012", "123456789012"),
        (MrnRecognizer(), "MRN: 12345678/12345678", "12345678/12345678"),
        (LicenseNumberRecognizer(), "NPI 123456789012345", "123456789012345"),
        (HealthPlanIdRecognizer(), "member ID: 12345678901234567", "12345678901234567"),
        (AccessionIdRecognizer(), "Accession #: S-12-34-56", "S-12-34-56"),
        (AccessionIdRecognizer(), "Specimen # 12345678901234567", "12345678901234567"),
    ],
)
def test_long_labeled_ids_taken_whole(recognizer, text, expected):
    [entity] = recognizer.analyze(text)
    assert entity.text == expected


@pytest.mark.parametrize(
    ("recognizer", "text", "expected"),
    [
        (MrnRecognizer(), "MRN: 1234567890123456.", "1234567890123456"),
        (MrnRecognizer(), "MRN: 1234567890123456, DOB", "1234567890123456"),
        (LicenseNumberRecognizer(), "NPI 99887766554433221100.", "99887766554433221100"),
        (HealthPlanIdRecognizer(), "policy # 000111222333444555666,", "000111222333444555666"),
        (AccessionIdRecognizer(), "Accession #: S-12-34-56-78.", "S-12-34-56-78"),
        (
            AccessionIdRecognizer(),
            "Specimen # SP99-00011122233344455, recv",
            "SP99-00011122233344455",
        ),
    ],
)
def test_long_labeled_ids_leave_trailing_punctuation(recognizer, text, expected):
    [entity] = recognizer.analyze(text)
    assert entity.text == expected


def test_long_mrn_leaves_no_tail_after_scrub():
    result = scrub("MRN: 1234567890123456")
    assert result.redacted == "MRN: [MRN_1]"


def test_mrn_does_not_swallow_a_following_date_or_word():
    [entity] = MrnRecognizer().analyze("MRN: 4859302 12/03/2024 seen")
    assert entity.text == "4859302"
    assert MrnRecognizer().analyze("MRN: 12/03/2024") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Report/accession ID: 03925557\nContact", "03925557"),
        ("filed under report/accession ID S24-0041873", "S24-0041873"),
        ("Accession number: 24/118203.", "24/118203"),
        ("Specimen # H24B10553 received", "H24B10553"),
    ],
)
def test_accession_labeled_forms(text, expected):
    [entity] = AccessionIdRecognizer().analyze(text)
    assert entity.type is EntityType.OTHER_UNIQUE_ID
    assert entity.text == expected


def test_accession_label_needs_a_plausible_value():
    assert AccessionIdRecognizer().analyze("accession number 12") == []
    assert AccessionIdRecognizer().analyze("the specimen number was not recorded") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Professional identifier: 062446465\nService", "062446465"),
        ("documenting nurse professional ID: LIC42774911", "LIC42774911"),
        ("License No. MD-0481772 (state)", "MD-0481772"),
        ("NPI 1487654320", "1487654320"),
        ("DEA # BK4471629", "BK4471629"),
        ("Discharging clinician ID: 031610531", "031610531"),
    ],
)
def test_license_labeled_forms(text, expected):
    [entity] = LicenseNumberRecognizer().analyze(text)
    assert entity.type is EntityType.LICENSE_NUMBER
    assert entity.text == expected


def test_license_label_without_number_not_matched():
    assert LicenseNumberRecognizer().analyze("holds a professional identifier on file") == []
    assert LicenseNumberRecognizer().analyze("driver license renewed in March") == []
