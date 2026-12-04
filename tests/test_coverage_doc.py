"""docs/coverage.md must match what the code detects.

The table is parsed by its first column (an ``EntityType`` value in
backticks) and by header names, so rewording the notes never breaks this.
Adding or removing a recognizer, NER label or stage-2 type without
updating the doc does.
"""

from pathlib import Path

import pytest

from localscrub.analyzer import scrub
from localscrub.entities import EntityType
from localscrub.recognizers import default_recognizers
from localscrub.recognizers.ner import I2B2_LABEL_MAP, OPENMED_LABEL_MAP
from localscrub.stage2 import STAGE2_TYPES

DOC = Path(__file__).resolve().parents[1] / "docs" / "coverage.md"

#: types the default stage-1 recognizers emit
STAGE1_TYPES = {
    EntityType.NAME,
    EntityType.DATE,
    EntityType.PHONE,
    EntityType.FAX,
    EntityType.EMAIL,
    EntityType.SSN,
    EntityType.MRN,
    EntityType.HEALTH_PLAN_ID,
    EntityType.ACCOUNT_NUMBER,
    EntityType.LICENSE_NUMBER,
    EntityType.URL,
    EntityType.IP_ADDRESS,
    EntityType.OTHER_UNIQUE_ID,
    EntityType.CREDIT_CARD,
}

#: one made-up example per stage-1 type, detected at or above the accept threshold
#: or escalated (either way redacted under that type)
EXAMPLES = {
    EntityType.NAME: "Patient: Alma Quimby",
    EntityType.DATE: "Seen 2024-03-15.",
    EntityType.PHONE: "Call 555-123-4567.",
    EntityType.FAX: "Fax 555-123-4567.",
    EntityType.EMAIL: "Mail test@example.com.",
    EntityType.SSN: "SSN 123-45-6789.",
    EntityType.MRN: "MRN: 12345678.",
    EntityType.HEALTH_PLAN_ID: "Member ID: ABC12345.",
    EntityType.ACCOUNT_NUMBER: "Account number 9876543.",
    EntityType.LICENSE_NUMBER: "License number RN12345.",
    EntityType.URL: "See https://example.com/x.",
    EntityType.IP_ADDRESS: "Host 10.0.0.1.",
    EntityType.OTHER_UNIQUE_ID: "Accession number S24-12345.",
    EntityType.CREDIT_CARD: "Card 4111 1111 1111 1111.",
}


def _table() -> dict[EntityType, dict[str, str]]:
    """Rows of the coverage table keyed by type; cells keyed by lowercased header."""
    lines = DOC.read_text(encoding="utf-8").splitlines()
    header_at = next(i for i, line in enumerate(lines) if line.startswith("| type |"))
    headers = [cell.strip().lower() for cell in lines[header_at].strip("|").split("|")]
    rows: dict[EntityType, dict[str, str]] = {}
    for line in lines[header_at + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        entity_type = EntityType(cells[0].strip("`"))
        assert entity_type not in rows, f"{entity_type} listed twice"
        rows[entity_type] = dict(zip(headers, cells, strict=True))
    return rows


def test_every_entity_type_has_one_row():
    assert set(_table()) == set(EntityType)


def test_default_recognizers_declare_expected_types():
    # FAX is not a declared entity_type: PhoneFaxRecognizer.entity_type_for emits it.
    declared = {r.entity_type for r in default_recognizers()}
    assert declared == STAGE1_TYPES - {EntityType.FAX}


@pytest.mark.parametrize("entity_type", sorted(STAGE1_TYPES))
def test_stage1_type_is_detected(entity_type):
    assert set(EXAMPLES) == STAGE1_TYPES
    result = scrub(EXAMPLES[entity_type])
    assert entity_type in {e.type for e in result.entities}


def test_doc_stage1_column_matches_code():
    table = _table()
    none = {t for t, row in table.items() if row["stage 1"] == "none"}
    assert none == set(EntityType) - STAGE1_TYPES
    names = {type(r).__name__ for r in default_recognizers()}
    for entity_type in STAGE1_TYPES:
        listed = {c.strip(" `") for c in table[entity_type]["stage 1"].split(",")}
        assert listed and listed <= names, (entity_type, listed)


def test_doc_ner_column_matches_label_maps():
    table = _table()
    mapped = set(I2B2_LABEL_MAP.values()) | set(OPENMED_LABEL_MAP.values())
    assert {t for t, row in table.items() if row["ner"] != "no"} == mapped
    assert all(table[t]["ner"] == "yes" for t in mapped)


def test_doc_stage2_column_matches_schema():
    table = _table()
    assert {t for t, row in table.items() if row["stage 2"] == "no"} == (
        set(EntityType) - set(STAGE2_TYPES)
    )
    assert {row["stage 2"] for row in table.values()} <= {"prompted", "schema only", "no"}
