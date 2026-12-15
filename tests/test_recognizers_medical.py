import pytest

from localscrub.analyzer import scrub
from localscrub.entities import EntityType
from localscrub.recognizers.medical import (
    AccessionIdRecognizer,
    HealthPlanIdRecognizer,
    LabeledIdRecognizer,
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


# --- label vocabulary and the separator (all values invented) ----------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("MRN: #QR-204418", "QR-204418"),
        ("MRN #: 4859302", "4859302"),
        ("MRN#: #4859302", "4859302"),
        ("MRN is #4859302", "4859302"),
        ("MRN number 4859302", "4859302"),
        ("Medical record: K10447392", "K10447392"),
        ("medical record 104473-QR", "104473-QR"),
        ("Medical Record No. 7704415", "7704415"),
        ("medical record ID 7704415", "7704415"),
        ("med rec #7704415", "7704415"),
        ("Med. rec. no. 7704415", "7704415"),
        ("record number 7704415", "7704415"),
        ("Record no. 7704415", "7704415"),
        ("chart # 066 889 980", "066 889 980"),
        ("Chart number: 095919/71", "095919/71"),
        ("Hospital number: 7704415", "7704415"),
        ("patient ID 7704415", "7704415"),
        ("Patient ID #7704415", "7704415"),
        ("patient number: 7704415", "7704415"),
        ("Pt. ID: QR-204418", "QR-204418"),
        ("pt # 7704415", "7704415"),
        ("Unit No: 7704415", "7704415"),
        ("MR# 7704415", "7704415"),
        ("MR no. 7704415", "7704415"),
        ("EMR # QR-204418", "QR-204418"),
        ("EHR ID: 7704415", "7704415"),
    ],
)
def test_mrn_label_vocabulary(text, expected):
    [entity] = MrnRecognizer().analyze(text)
    assert entity.type is EntityType.MRN
    assert entity.text == expected
    assert entity.confidence == 0.90
    assert "#" not in entity.text


@pytest.mark.parametrize(
    "text",
    [
        "the medical record shows improvement since 2019",
        "medical records were requested",
        "chart no longer kept on paper",
        "patient no longer takes aspirin",
        "a record number of 12345 patients enrolled",
        "unit number 4 West",
        "unit # 4B12 is closed",  # "unit" takes "number" or "no.", not a bare "#"
        "MR angiography 2019 unremarkable",
        "mr no. 7704415",  # the abbreviations are upper case only
        "Mr No was seen",
        "EMR: Vendor2024",  # no ID word
        "EMR downtime 02:00-04:00",
        "apt # 4B127",
    ],
)
def test_mrn_label_vocabulary_negatives(text):
    assert MrnRecognizer().analyze(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("insurance ID: QR-204418", "QR-204418"),
        ("Insurance ID #4410-2381", "4410-2381"),
        ("insurance number 441023817", "441023817"),
        ("Insurance no. 441023817", "441023817"),
        ("insurance policy number: QRT20441877", "QRT20441877"),
        ("insurance policy # QRT20441877", "QRT20441877"),
        ("insurance member ID QRT20441877", "QRT20441877"),
        ("insurance plan #77120-K", "77120-K"),
        ("insurance #QR-204418", "QR-204418"),
        ("health insurance number: 441023817", "441023817"),
        ("medical insurance ID 441023817", "441023817"),
        ("Ins. ID: 441023817", "441023817"),
        ("ins # QR-204418", "QR-204418"),
        ("ins policy #QR-204418", "QR-204418"),
        ("health plan ID: QRT20441877", "QRT20441877"),
        ("health plan number QRT20441877", "QRT20441877"),
        ("health card number 4410-2381-77", "4410-2381-77"),
        ("Health ID: QR-204418", "QR-204418"),
        ("Medicare number 4410-2381-77", "4410-2381-77"),
        ("Medicare # QR-204418", "QR-204418"),
        ("Medicaid ID: 441023817", "441023817"),
        ("coverage number 441023817", "441023817"),
        ("plan ID is QR-204418", "QR-204418"),
    ],
)
def test_health_plan_label_vocabulary(text, expected):
    [entity] = HealthPlanIdRecognizer().analyze(text)
    assert entity.type is EntityType.HEALTH_PLAN_ID
    assert entity.text == expected
    assert entity.confidence == 0.85


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Insurance: QR-204418", "QR-204418"),
        ("her insurance is QR-204418", "QR-204418"),
        ("insurance policy: QRT20441877", "QRT20441877"),
        ("Insurance: #QR-204418", "QR-204418"),
        ("health plan: QRT20441877", "QRT20441877"),
    ],
)
def test_insurance_without_an_id_word_is_escalated(text, expected):
    [entity] = HealthPlanIdRecognizer().analyze(text)
    assert entity.text == expected
    assert entity.confidence == 0.60


@pytest.mark.parametrize(
    "text",
    [
        "insurance plan changed in 2024",
        "insurance policy QRT20441877",  # no ID word and no separator
        "health plan 2024-2025 benefits",
        "insurance is active through the employer",
        "Insurance: Medicare Part B",
        "insurance covers 12 visits per year",
        "Ins: 70/30 mix, 20 units",
        "his plan is QR-204418",  # "plan" alone is not a label
        "member no longer covered",
        "HMO plan since 2019",
        "ins: QR-204418",  # "ins" needs an ID word
        "instead of ID 4410-2381",
    ],
)
def test_health_plan_label_vocabulary_negatives(text):
    assert HealthPlanIdRecognizer().analyze(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Encounter #20441877", "20441877"),
        ("encounter number: 20441877", "20441877"),
        ("Encounter ID E-2044187", "E-2044187"),
        ("Visit ID: V-2044187", "V-2044187"),
        ("visit no. 20441877", "20441877"),
        ("Case number 2044-18772", "2044-18772"),
        ("case #QR-204418", "QR-204418"),
        ("Claim #: QR20441877", "QR20441877"),
        ("claim number is QR20441877", "QR20441877"),
        ("Referral # 20441877", "20441877"),
        ("Authorization number: 20441877", "20441877"),
        ("authorisation no. 20441877", "20441877"),
        ("Auth. code QR-20441", "QR-20441"),
        ("Admission number 20441877", "20441877"),
        ("Episode ID: 20441877", "20441877"),
        ("Order no. 20441877", "20441877"),
        ("Requisition # QR20441877", "QR20441877"),
        ("Reference number: 20441877", "20441877"),
        ("Ref. no. 20441877", "20441877"),
        ("reference code: QR-20441", "QR-20441"),
        ("Confirmation number QR20441", "QR20441"),
        ("CSN: 20441877", "20441877"),
        ("CSN number 20441877", "20441877"),
        ("FIN 20441877", "20441877"),
    ],
)
def test_labeled_encounter_numbers(text, expected):
    [entity] = LabeledIdRecognizer().analyze(text)
    assert entity.type is EntityType.OTHER_UNIQUE_ID
    assert entity.text == expected
    assert entity.confidence == 0.85


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(ID: 20441877)", "20441877"),
        ("ID #A-55210", "A-55210"),
        ("ID#: QR-55210", "QR-55210"),
        ("ID no.: 20441877", "20441877"),
        ("Site ID: 55210", "55210"),
        ("id: qr-55210", "qr-55210"),
    ],
)
def test_bare_id_label_is_escalated(text, expected):
    [entity] = LabeledIdRecognizer().analyze(text)
    assert entity.type is EntityType.OTHER_UNIQUE_ID
    assert entity.text == expected
    assert entity.confidence == 0.60


@pytest.mark.parametrize(
    "text",
    [
        "visit number 3 of 6 completed",
        "case no. 2 in the series",
        "order #2 placed",
        "order no changes to therapy",
        "reference range 70-99 mg/dL",
        "ref. no change from prior",
        "encounter 20441877",  # no ID word
        "ID 20441877",  # a bare ID needs a colon or a number sign
        "ID: verified at the desk",
        "ID: 5521",  # too short
        "PMID: 34567890",
        "Paid: 12345 units",
        "valid: 20240 samples",
        "csn: 20441877",  # the system abbreviations are upper case only
        "FIN 2024 budget",
        "fin 20441877",
    ],
)
def test_labeled_id_negatives(text):
    assert LabeledIdRecognizer().analyze(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Accession number: #24/118203", "24/118203"),
        ("Specimen # : H24B10553", "H24B10553"),
    ],
)
def test_accession_separator(text, expected):
    [entity] = AccessionIdRecognizer().analyze(text)
    assert entity.text == expected


def test_license_separator():
    [entity] = LicenseNumberRecognizer().analyze("License number: #MD-0481772")
    assert entity.text == "MD-0481772"


@pytest.mark.parametrize(
    ("text", "entity_type", "redacted"),
    [
        # a specific label keeps its type over the bare "ID" label
        ("Patient ID: 7704415 on file", EntityType.MRN, "Patient ID: [MRN_1] on file"),
        (
            "Member ID: QRT20441877 on file",
            EntityType.HEALTH_PLAN_ID,
            "Member ID: [HEALTH_PLAN_ID_1] on file",
        ),
        (
            "Visit ID: V-2044187 on file",
            EntityType.OTHER_UNIQUE_ID,
            "Visit ID: [OTHER_UNIQUE_ID_1] on file",
        ),
        # the number sign and the label stay in the text
        ("MRN: #QR-204418 on file", EntityType.MRN, "MRN: #[MRN_1] on file"),
    ],
)
def test_specific_label_wins_and_is_not_escalated(text, entity_type, redacted):
    result = scrub(text)
    [entity] = result.entities
    assert entity.type is entity_type
    assert result.redacted == redacted
    assert result.escalations == ()


@pytest.mark.parametrize(
    ("recognizer", "text"),
    [
        # a word that ends a line and a word that starts the next are not one label
        (LabeledIdRecognizer(), "## Order\nCode: B7310 walking frame"),
        (LabeledIdRecognizer(), "Reason for visit\nNo. 20441877 on the list"),
        (LabeledIdRecognizer(), "CSN\r\nNumber 20441877 on the list"),
        (MrnRecognizer(), "Updated the chart\nNumber 4471902 was called"),
        (MrnRecognizer(), "Copied to the medical\nrecord 4471902 today"),
        (HealthPlanIdRecognizer(), "Discussed the plan\nNo. 20441877 on the list"),
        (HealthPlanIdRecognizer(), "Has a health\nplan: QR-204418"),
        (LicenseNumberRecognizer(), "Renewed the license\nNo. 20441877 on the list"),
        (AccessionIdRecognizer(), "Sent the specimen\nNo. 20441877 on the list"),
    ],
)
def test_label_does_not_span_a_line_break(recognizer, text):
    assert recognizer.analyze(text) == []


@pytest.mark.parametrize(
    ("recognizer", "text", "expected"),
    [
        # the value may stand on the line after its label
        (MrnRecognizer(), "MRN:\n4471902", "4471902"),
        (MrnRecognizer(), "Chart number\n  4471902", "4471902"),
        (LabeledIdRecognizer(), "Visit number:\r\n20441877", "20441877"),
        (HealthPlanIdRecognizer(), "Member ID\nQRT20441877", "QRT20441877"),
        (LicenseNumberRecognizer(), "License number:\nMD-0481772", "MD-0481772"),
        (AccessionIdRecognizer(), "Accession #:\nS24-118204", "S24-118204"),
        # tabs, several spaces and a no-break space inside a label are fine
        (MrnRecognizer(), "medical  record\tnumber 4471902", "4471902"),
        (LabeledIdRecognizer(), "Visit\t ID: 20441877", "20441877"),
        (LabeledIdRecognizer(), "Claim number: QR20441877", "QR20441877"),
        (HealthPlanIdRecognizer(), "health \tinsurance  policy number QR-204418", "QR-204418"),
    ],
)
def test_value_on_the_next_line_and_wide_gaps_in_a_label(recognizer, text, expected):
    [entity] = recognizer.analyze(text)
    assert entity.text == expected


def test_id_word_on_its_own_line_falls_back_to_the_bare_id_label():
    # "Member" ends one line and "ID:" starts the next: not a health plan
    # label, but the bare "ID:" still marks an identifier (fail closed)
    result = scrub("Member\nID: QRT20441877 on file")
    [entity] = result.entities
    assert entity.type is EntityType.OTHER_UNIQUE_ID
    assert entity.confidence == 0.60
    assert result.redacted == "Member\nID: [OTHER_UNIQUE_ID_1] on file"


def test_insurer_without_an_id_word_is_escalated():
    [entity] = HealthPlanIdRecognizer().analyze("Insurer: QR-204418")
    assert entity.text == "QR-204418"
    assert entity.confidence == 0.60


@pytest.mark.parametrize(
    "text",
    [
        # the short forms are a label only with an ID word
        "Ins.: QR-204418",
        "insur: QR-204418",
        "Insur. is QR-204418",
        "health ins: QR-204418",
        "ins plan: QR-204418",
    ],
)
def test_short_insurance_forms_need_an_id_word(text):
    assert HealthPlanIdRecognizer().analyze(text) == []
