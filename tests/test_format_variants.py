"""Every real-world format in the fixture table is redacted, exactly; negatives are not."""

import pytest

from fixtures.format_variants import ACCEPT, NEGATIVES, VARIANTS
from localscrub.analyzer import scrub


@pytest.mark.parametrize(("text", "entity_type", "span", "band"), VARIANTS)
def test_format_variant_redacted_exactly(text, entity_type, span, band):
    result = scrub(text)
    hits = [e for e in result.entities if e.type is entity_type and e.text == span]
    assert hits, [(e.type, e.text, e.confidence) for e in result.entities]
    [entity] = hits
    assert text[entity.start : entity.end] == span
    assert span not in result.redacted
    escalated = any(x.start <= entity.start and entity.end <= x.end for x in result.escalations)
    assert escalated is (band != ACCEPT), (entity.confidence, band)


@pytest.mark.parametrize("text", NEGATIVES)
def test_ordinary_clinical_text_untouched(text):
    result = scrub(text)
    assert result.redacted == text, [(e.type, e.text, e.confidence) for e in result.entities]
