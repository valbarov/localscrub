import re
from typing import ClassVar

from localscrub.analyzer import Analyzer, scrub
from localscrub.config import ScrubConfig
from localscrub.entities import EntityType
from localscrub.recognizers.base import Pattern, RegexRecognizer


def make_recognizer(etype, regex, conf, rec_name="toy"):
    # Distinct parameter names: a name assigned in a class body cannot also be
    # read from the enclosing function scope.
    class Toy(RegexRecognizer):
        name: ClassVar[str] = rec_name
        entity_type: ClassVar[EntityType] = etype
        patterns: ClassVar[tuple[Pattern, ...]] = (Pattern(re.compile(regex), confidence=conf),)

    return Toy()


def test_high_confidence_accepted_and_redacted():
    analyzer = Analyzer([make_recognizer(EntityType.SSN, r"AAA", 0.9)])
    result = analyzer.analyze("x AAA y")
    assert [e.type for e in result.entities] == [EntityType.SSN]
    assert result.redacted == "x [SSN_1] y"
    assert not result.escalated


def test_below_floor_dropped_silently():
    analyzer = Analyzer([make_recognizer(EntityType.SSN, r"AAA", 0.3)])
    result = analyzer.analyze("x AAA y")
    assert result.entities == ()
    assert result.escalations == ()
    assert result.redacted == "x AAA y"


def test_escalation_band_redacts_and_escalates():
    analyzer = Analyzer([make_recognizer(EntityType.PHONE, r"AAA", 0.6)])
    result = analyzer.analyze("x AAA y")
    assert result.redacted == "x [PHONE_1] y"
    assert result.escalated
    [esc] = result.escalations
    assert esc.reason == "low_confidence"
    assert esc.text == "AAA"


def test_redact_escalated_false_leaves_band_unredacted():
    analyzer = Analyzer(
        [make_recognizer(EntityType.PHONE, r"AAA", 0.6)],
        config=ScrubConfig(redact_escalated=False),
    )
    result = analyzer.analyze("x AAA y")
    assert result.redacted == "x AAA y"
    assert result.entities == ()
    assert [esc.reason for esc in result.escalations] == ["low_confidence"]


def test_overlap_higher_confidence_wins():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.URL, r"AAABBB", 0.9, "long"),
            make_recognizer(EntityType.EMAIL, r"BBB", 0.5, "short"),
        ]
    )
    result = analyzer.analyze("x AAABBB y")
    assert [e.type for e in result.entities] == [EntityType.URL]
    # margin 0.4 > ambiguity_margin: loser is discarded, not escalated
    assert result.escalations == ()


def test_overlap_close_call_escalates_ambiguous_type():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.ACCOUNT_NUMBER, r"AAABBB", 0.9, "acct"),
            make_recognizer(EntityType.PHONE, r"BBB", 0.85, "phone"),
        ]
    )
    result = analyzer.analyze("x AAABBB y")
    assert [e.type for e in result.entities] == [EntityType.ACCOUNT_NUMBER]
    [esc] = result.escalations
    assert esc.reason == "ambiguous_type"
    assert [c.type for c in esc.candidates] == [EntityType.ACCOUNT_NUMBER, EntityType.PHONE]


def test_same_type_overlap_resolved_silently():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.URL, r"AAABBB", 0.9, "long"),
            make_recognizer(EntityType.URL, r"BBB", 0.85, "short"),
        ]
    )
    result = analyzer.analyze("x AAABBB y")
    assert len(result.entities) == 1
    assert result.escalations == ()


def test_entities_ordered_by_position():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.SSN, r"AAA", 0.85, "a"),
            make_recognizer(EntityType.EMAIL, r"BBB", 0.95, "b"),
        ]
    )
    result = analyzer.analyze("AAA then BBB")
    assert [e.text for e in result.entities] == ["AAA", "BBB"]


def test_scrub_end_to_end_synthetic_note():
    note = (
        "Pt (MRN: 4859302) is a 92-year-old admitted 2024-03-15. "
        "Contact: jane.doe@example.com, phone (555) 015-0123, SSN 123-45-6789. "
        "Sent from 192.0.2.14."
    )
    result = scrub(note)
    types = {e.type for e in result.entities}
    assert {
        EntityType.MRN,
        EntityType.DATE,
        EntityType.EMAIL,
        EntityType.PHONE,
        EntityType.SSN,
        EntityType.IP_ADDRESS,
    } <= types
    for entity in result.entities:
        assert entity.text not in result.redacted


# --- partial overlaps: the loser's extra coverage is kept (union span) ---


def test_partial_overlap_same_type_merges_to_union():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.URL, r"AAABBB", 0.9, "left"),
            make_recognizer(EntityType.URL, r"BBBCCC", 0.85, "right"),
        ]
    )
    result = analyzer.analyze("x AAABBBCCC y")
    [url] = result.entities
    assert (url.type, url.text, url.confidence) == (EntityType.URL, "AAABBBCCC", 0.9)
    assert result.redacted == "x [URL_1] y"
    assert result.escalations == ()


def test_partial_overlap_different_type_keeps_winner_type():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.URL, r"AAABBB", 0.95, "url"),
            make_recognizer(EntityType.EMAIL, r"BBBCCC", 0.82, "email"),
        ]
    )
    result = analyzer.analyze("x AAABBBCCC y")
    [entity] = result.entities
    assert (entity.type, entity.text) == (EntityType.URL, "AAABBBCCC")
    assert result.redacted == "x [URL_1] y"
    assert result.escalations == ()  # margin 0.13 > ambiguity_margin


def test_partial_overlap_close_call_escalates_and_still_merges():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.ACCOUNT_NUMBER, r"AAABBB", 0.9, "acct"),
            make_recognizer(EntityType.PHONE, r"BBBCCC", 0.85, "phone"),
        ]
    )
    result = analyzer.analyze("x AAABBBCCC y")
    [entity] = result.entities
    assert (entity.type, entity.text) == (EntityType.ACCOUNT_NUMBER, "AAABBBCCC")
    [esc] = result.escalations
    assert (esc.reason, esc.text) == ("ambiguous_type", "BBBCCC")
    assert [c.type for c in esc.candidates] == [EntityType.ACCOUNT_NUMBER, EntityType.PHONE]


def test_candidate_inside_winner_changes_nothing():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.URL, r"AAABBBCCC", 0.9, "long"),
            make_recognizer(EntityType.EMAIL, r"BBB", 0.85, "short"),
        ]
    )
    result = analyzer.analyze("x AAABBBCCC y")
    [url] = result.entities
    assert (url.type, url.text) == (EntityType.URL, "AAABBBCCC")


def test_candidate_containing_winner_labels_the_union():
    # An email inside a URL: the email wins on confidence, but the URL names
    # the identifier as a whole, so one URL entity covers all of it.
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.EMAIL, r"BBB", 0.95, "email"),
            make_recognizer(EntityType.URL, r"AAABBBCCC", 0.82, "url"),
        ]
    )
    result = analyzer.analyze("x AAABBBCCC y")
    [url] = result.entities
    assert (url.type, url.text, url.confidence) == (EntityType.URL, "AAABBBCCC", 0.95)
    assert result.redacted == "x [URL_1] y"


def test_full_name_containing_surname_redacts_the_given_name():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.NAME, r"QUIMBY", 0.95, "ner"),
            make_recognizer(EntityType.NAME, r"TIMMY QUIMBY", 0.85, "label"),
        ]
    )
    result = analyzer.analyze("Patient: TIMMY QUIMBY")
    assert result.redacted == "Patient: [NAME_1]"
    assert [e.text for e in result.entities] == ["TIMMY QUIMBY"]


def test_three_way_chain_merges_into_one_span():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.ACCOUNT_NUMBER, r"1122", 0.95, "a"),
            make_recognizer(EntityType.ACCOUNT_NUMBER, r"2233", 0.9, "b"),
            make_recognizer(EntityType.ACCOUNT_NUMBER, r"3344", 0.85, "c"),
        ]
    )
    result = analyzer.analyze("x 11223344 y")
    [entity] = result.entities
    assert entity.text == "11223344"
    assert result.redacted == "x [ACCOUNT_NUMBER_1] y"


def test_bridging_candidate_merges_two_accepted_spans():
    # A and C are accepted apart; B (ranked last) overlaps both and covers
    # the gap. The union takes the best winner's type; B does not contain
    # both, so no relabel.
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.MRN, r"112", 0.95, "a"),
            make_recognizer(EntityType.ACCOUNT_NUMBER, r"344", 0.9, "c"),
            make_recognizer(EntityType.PHONE, r"2233", 0.82, "b"),
        ]
    )
    result = analyzer.analyze("x 11223344 y")
    [entity] = result.entities
    assert (entity.type, entity.text, entity.confidence) == (EntityType.MRN, "11223344", 0.95)
    assert result.redacted == "x [MRN_1] y"
    assert result.escalations == ()


def test_band_candidate_not_redacted_alone_does_not_extend():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.URL, r"AAABBB", 0.9, "url"),
            make_recognizer(EntityType.EMAIL, r"BBBCCC", 0.6, "email"),
        ],
        config=ScrubConfig(redact_escalated=False),
    )
    result = analyzer.analyze("x AAABBBCCC y")
    [url] = result.entities
    assert url.text == "AAABBB"
    assert result.redacted == "x [URL_1]CCC y"
    assert result.escalations == ()


def test_below_floor_candidate_does_not_extend():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.URL, r"AAABBB", 0.9, "url"),
            make_recognizer(EntityType.EMAIL, r"BBBCCC", 0.3, "email"),
        ]
    )
    result = analyzer.analyze("x AAABBBCCC y")
    assert result.redacted == "x [URL_1]CCC y"


def test_band_candidate_extends_fail_closed_and_stays_escalated():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.URL, r"AAABBB", 0.9, "url"),
            make_recognizer(EntityType.EMAIL, r"BBBCCC", 0.6, "email"),
        ]
    )
    result = analyzer.analyze("x AAABBBCCC y")
    [url] = result.entities
    assert (url.type, url.text, url.confidence) == (EntityType.URL, "AAABBBCCC", 0.9)
    assert result.redacted == "x [URL_1] y"
    [esc] = result.escalations
    assert (esc.reason, esc.text) == ("low_confidence", "BBBCCC")


def test_band_candidate_already_ambiguous_is_not_escalated_twice():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.ACCOUNT_NUMBER, r"AAABBB", 0.85, "acct"),
            make_recognizer(EntityType.PHONE, r"BBBCCC", 0.78, "phone"),
        ]
    )
    result = analyzer.analyze("x AAABBBCCC y")
    assert result.redacted == "x [ACCOUNT_NUMBER_1] y"
    assert [(e.reason, e.text) for e in result.escalations] == [("ambiguous_type", "BBBCCC")]


def test_low_band_union_is_one_low_confidence_escalation():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.PHONE, r"AAABBB", 0.6, "a"),
            make_recognizer(EntityType.PHONE, r"BBBCCC", 0.5, "b"),
        ]
    )
    result = analyzer.analyze("x AAABBBCCC y")
    assert result.redacted == "x [PHONE_1] y"
    [esc] = result.escalations
    assert (esc.reason, esc.text) == ("low_confidence", "AAABBBCCC")


def test_union_placeholders_numbered_stably():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.URL, r"AAAB", 0.95, "left"),
            make_recognizer(EntityType.URL, r"ABBB", 0.85, "right"),
            make_recognizer(EntityType.URL, r"CCC", 0.9, "other"),
        ]
    )
    result = analyzer.analyze("x CCC y AAABBB z AAABBB")
    assert result.redacted == "x [URL_1] y [URL_2] z [URL_2]"
    assert [e.text for e in result.entities] == ["CCC", "AAABBB", "AAABBB"]
    for e in result.entities:
        assert e.text == result.text[e.start : e.end]


def test_scrub_url_with_embedded_email_redacts_whole_url():
    result = scrub("See https://portal.example.org/u?email=alma.q@example.org now")
    assert result.redacted == "See [URL_1] now"
    [url] = result.entities
    assert url.type is EntityType.URL
    assert url.text == "https://portal.example.org/u?email=alma.q@example.org"


def test_candidate_covered_by_adjacent_spans_does_not_merge_them():
    analyzer = Analyzer(
        [
            make_recognizer(EntityType.MRN, r"1122", 0.95, "a"),
            make_recognizer(EntityType.ACCOUNT_NUMBER, r"3344", 0.9, "c"),
            make_recognizer(EntityType.PHONE, r"2233", 0.82, "b"),
        ]
    )
    result = analyzer.analyze("x 11223344 y")
    assert result.redacted == "x [MRN_1][ACCOUNT_NUMBER_1] y"
