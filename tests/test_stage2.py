import hashlib
import json
import re

import pytest

from localscrub.analyzer import Escalation, ScrubResult, apply_stage2, scrub
from localscrub.config import ScrubConfig
from localscrub.entities import Entity, EntityType, Stage
from localscrub.evaluation import evaluate
from localscrub.llm import GenerationInfo, OllamaError
from localscrub.redact import apply_redactions
from localscrub.stage2 import STAGE2_TYPES, ExtractionStats, LlmExtractor, extraction_prompt

NOTE = (
    "Pt Alma Quimby seen by Dr. Otto Fenwick. Alma Quimby lives at "
    "12 Alder St, Cedar Vale, OH 44120. Contact test@example.com."
)


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return self.reply


def reply_with(*entities):
    return json.dumps({"entities": [{"type": t, "text": s} for t, s in entities]})


def test_extractor_locates_all_occurrences():
    client = FakeClient(reply_with(("NAME", "Alma Quimby")))
    [first, second] = LlmExtractor(client).extract(NOTE)
    assert (first.start, first.text) == (3, "Alma Quimby")
    assert NOTE[second.start : second.end] == "Alma Quimby"
    assert first.stage is Stage.LLM


def test_extractor_prefers_longer_overlapping_snippet():
    client = FakeClient(reply_with(("NAME", "Otto Fenwick"), ("NAME", "Fenwick")))
    entities = LlmExtractor(client).extract(NOTE)
    assert [e.text for e in entities] == ["Otto Fenwick"]


def test_extractor_merges_partly_overlapping_snippets_into_their_union():
    # Neither snippet holds the other: dropping the shorter would leave
    # "Otto " in the text.
    client = FakeClient(reply_with(("NAME", "Otto Fenwick"), ("NAME", "Fenwick, RN noted")))
    text = "Seen by Otto Fenwick, RN noted no change."
    [entity] = LlmExtractor(client).extract(text)
    assert entity.text == "Otto Fenwick, RN noted"
    assert (entity.type, entity.stage) == (EntityType.NAME, Stage.LLM)


def test_extractor_union_takes_the_type_of_the_longest_snippet():
    client = FakeClient(reply_with(("NAME", "old mill"), ("OTHER_UNIQUE_ID", "mill on Pine Road")))
    text = "He worked at the old mill on Pine Road."
    [entity] = LlmExtractor(client).extract(text)
    assert entity.text == "old mill on Pine Road"
    assert entity.type is EntityType.OTHER_UNIQUE_ID


def test_extractor_skips_absent_and_invalid_items():
    client = FakeClient(
        reply_with(
            ("NAME", "Nobody Here"),  # not in the text
            ("FULL_FACE_PHOTO", "Alma"),  # type not allowed in text
            ("BANANA", "Alma"),  # not a type at all
            ("NAME", ""),  # empty snippet
            ("GEO_SUBDIVISION", "Cedar Vale, OH 44120"),
        )
    )
    extractor = LlmExtractor(client)
    [entity] = extractor.extract(NOTE)
    assert entity.type is EntityType.GEO_SUBDIVISION
    assert extractor.last_stats == ExtractionStats(items=5, located=1, unmatched=1, invalid=3)


# --- tolerant snippet matching ------------------------------------------------


def found(note, *snippets, etype="NAME"):
    """(entities, stats) for a reply listing ``snippets``; checks offsets are exact."""
    extractor = LlmExtractor(FakeClient(reply_with(*((etype, s) for s in snippets))))
    entities = extractor.extract(note)
    for e in entities:
        assert note[e.start : e.end] == e.text
    return entities, extractor.last_stats


def test_snippet_matches_other_letter_case():
    note = "QUIMBY, ALMA\nPt Alma Quimby seen; quimby family history noted."
    entities, stats = found(note, "Quimby")
    # a capitalized snippet needs a capital in the note: lowercase "quimby" is skipped
    assert [e.text for e in entities] == ["QUIMBY", "Quimby"]
    assert entities[0].start == 0
    assert stats.unmatched == 0


def test_lowercase_snippet_matches_any_case():
    entities, _ = found("Seen at CEDAR VALE clinic, Cedar Vale.", "cedar vale", etype="NAME")
    assert [e.text for e in entities] == ["CEDAR VALE", "Cedar Vale"]


@pytest.mark.parametrize("gap", ["\n", "\r\n", "  ", "\t", " ", " \r\n\t ", " \n"], ids=repr)
def test_whitespace_run_matches_any_whitespace_run(gap):
    note = f"Lives at 123 Elm Street{gap}Springfield since 2019."
    [entity], stats = found(note, "123 Elm Street Springfield", etype="GEO_SUBDIVISION")
    assert entity.text == f"123 Elm Street{gap}Springfield"
    assert entity.start == note.index("123")
    assert stats.unmatched == 0


def test_snippet_whitespace_also_tolerant():
    # the model's own line break / NBSP / padding must not stop a match
    note = "Lives at 123 Elm Street Springfield."
    [entity], _ = found(note, " 123 Elm Street\nSpringfield ", etype="GEO_SUBDIVISION")
    assert entity.text == "123 Elm Street Springfield"


def test_snippet_never_matches_inside_a_word():
    note = "Seen May 3. Maybe better by May. Mayor visited; dismayed. MAY 3 recheck."
    entities, _ = found(note, "May", etype="DATE")
    assert [(e.start, e.text) for e in entities] == [
        (5, "May"),
        (note.index("by May") + 3, "May"),
        (note.index("MAY"), "MAY"),
    ]
    redacted = scrub(note, stage2=LlmExtractor(FakeClient(reply_with(("DATE", "May"))))).redacted
    assert "Maybe" in redacted and "Mayor" in redacted and "dismayed" in redacted


def test_capitalized_snippet_skips_lowercase_common_word():
    note = "Pt may resume diet. Follow up in May."
    entities, _ = found(note, "May", etype="DATE")
    assert [e.start for e in entities] == [note.index("May.")]


def test_snippet_with_digits_respects_number_boundaries():
    note = "Seen May 3, May 31 and May 30."
    entities, _ = found(note, "May 3", etype="DATE")
    assert [e.start for e in entities] == [5]
    # a letter next to a digit is a boundary: a glued label does not block an ID
    [mrn], _ = found("MRN1234 and ref 912345.", "1234", etype="MRN")
    assert (mrn.start, mrn.text) == (3, "1234")


def test_short_snippet_is_case_sensitive_and_word_bounded():
    note = "Al moved from AL to Alabama, per Smith et al. Al agrees."
    entities, _ = found(note, "Al")
    assert [e.start for e in entities] == [0, note.index("Al agrees")]


def test_unicode_case_variants():
    note = "JOSÉ PEÑA. Pt José Peña, son of josé."
    entities, _ = found(note, "José Peña")
    assert [e.text for e in entities] == ["JOSÉ PEÑA", "José Peña"]


@pytest.mark.parametrize(
    ("note", "snippet", "expected"),
    [
        ("Lives at 9 Große Straße, Cedar Vale.", "STRASSE", "Straße"),
        ("Lives at 9 GROSSE STRASSE, Cedar Vale.", "Straße", "STRASSE"),
        ("Lives at 9 Große Straße, Cedar Vale.", "große straße", "Große Straße"),
    ],
)
def test_casefold_length_changes_keep_exact_offsets(note, snippet, expected):
    [entity], _ = found(note, snippet, etype="GEO_SUBDIVISION")
    assert entity.text == expected
    assert entity.start == note.index(expected)


def test_offsets_exact_after_expanding_characters():
    # "ß" and "İ" fold to two characters each; later offsets must not drift
    note = "Straße İzmir ßß. Dr. Otto Fenwick, then FENWICK again."
    entities, _ = found(note, "Fenwick")
    assert [(e.start, e.text) for e in entities] == [
        (note.index("Fenwick"), "Fenwick"),
        (note.index("FENWICK"), "FENWICK"),
    ]


def test_trailing_and_wrapping_punctuation_is_optional():
    note = "Pt Alma Quimby seen. Spoke with Alma Quimby."
    entities, stats = found(note, "Alma Quimby.", '"Alma Quimby"')
    assert [e.start for e in entities] == [3, note.index("with") + 5]
    assert entities[-1].text == "Alma Quimby."  # the fuller form wins where it occurs
    assert stats.unmatched == 0


def test_punctuation_only_snippet_is_invalid():
    entities, stats = found(NOTE, ".", '""')
    assert entities == ()
    assert (stats.invalid, stats.unmatched) == (2, 0)


def test_exact_matches_still_match():
    # everything that matched before as a whole word still matches, same span
    for snippet in ("Alma Quimby", "Otto Fenwick", "12 Alder St", "Cedar Vale, OH 44120", "Dr."):
        entities, _ = found(NOTE, snippet)
        assert {e.start for e in entities} == {
            m.start() for m in re.finditer(re.escape(snippet), NOTE)
        }


def test_many_repeated_occurrences():
    note = "Alma Quimby; " * 500
    entities, _ = found(note, "Alma Quimby")
    assert len(entities) == 500
    assert [e.start for e in entities] == [i * 13 for i in range(500)]


def test_unmatched_and_invalid_items_are_counted_not_raised():
    reply = json.dumps(
        {
            "entities": [
                {"type": "NAME", "text": "Alma Quimby"},
                {"type": "NAME", "text": "A. Quimby"},  # paraphrased: occurs nowhere
                {"type": "DATE", "text": "March 3rd"},  # normalized: occurs nowhere
                {"type": "NAME", "text": 1947},  # non-string text
                {"type": "NAME", "text": None},
                {"type": ["NAME"], "text": "Alma"},  # unhashable type
                {"type": "NAME"},  # no text at all
                "Alma Quimby",  # not an object
                42,
            ]
        }
    )
    extractor = LlmExtractor(FakeClient(reply))
    entities = extractor.extract(NOTE)
    assert {e.text for e in entities} == {"Alma Quimby"}
    assert extractor.last_stats == ExtractionStats(items=9, located=1, unmatched=2, invalid=6)


def test_stats_reset_when_extraction_fails():
    extractor = LlmExtractor(FakeClient(reply_with(("NAME", "Nobody"))))
    extractor.extract(NOTE)
    assert extractor.last_stats.unmatched == 1
    extractor.client = FakeClient("not json")
    with pytest.raises(OllamaError):
        extractor.extract(NOTE)
    assert extractor.last_stats is None


def test_matching_50kb_note_with_50_snippets_is_fast():
    import time

    names = [f"Zorvan{chr(65 + i % 26)}{chr(97 + i // 26)}x Quell" for i in range(50)]
    filler = "Pt seen in clinic today; vitals stable, Straße review pending. "
    note = "".join(f"{filler}{names[i % 50].upper()}. " for i in range(650))
    assert len(note) >= 50_000
    snippets = [*names[:40], *(f"Absent{i} Person" for i in range(10))]
    start = time.perf_counter()
    entities, stats = found(note, *snippets)
    elapsed = time.perf_counter() - start
    assert elapsed < 2.0  # about 0.1 s on a laptop; loose bound for slow CI
    # the note takes several windows; the fake gives every window the same reply
    assert stats.windows > 1
    assert stats.unmatched == 10 * stats.windows
    assert {e.text for e in entities} <= {n.upper() for n in names}
    assert len({e.text for e in entities}) == 40


def test_extractor_raises_on_malformed_reply():
    with pytest.raises(OllamaError, match="schema-shaped"):
        LlmExtractor(FakeClient("not json")).extract(NOTE)


def test_truncated_reply_salvages_complete_items():
    # num_predict can cut a long extraction list mid-object; every complete
    # item before the cut must survive.
    truncated = (
        '{\n  "entities": [\n'
        '    {"type": "NAME", "text": "Alma Quimby"},\n'
        '    {"type": "NAME", "text": "Otto Fenwick"},\n'
        '    {"type": "GEO_SUBDIVISION", "text": "Cedar Va'
    )
    entities = LlmExtractor(FakeClient(truncated)).extract(NOTE)
    assert sorted({e.text for e in entities}) == ["Alma Quimby", "Otto Fenwick"]


def test_truncated_reply_with_no_complete_item_raises():
    with pytest.raises(OllamaError, match="schema-shaped"):
        LlmExtractor(FakeClient('{"entities": [{"type": "NAME", "te')).extract(NOTE)


def test_full_face_photo_excluded_from_stage2_types():
    assert EntityType.FULL_FACE_PHOTO not in STAGE2_TYPES


FLAGGED = "Stage 1 flagged these uncertain spans"


def flagged_lines(prompt):
    """(text, start, end) of each flagged span a prompt lists."""
    found = re.findall(r'^- "(.*)" \(chars (\d+)-(\d+), reason: ', prompt, re.MULTILINE)
    return [(text, int(start), int(end)) for text, start, end in found]


def test_flagged_spans_go_to_a_second_prompt_only():
    client = FakeClient(reply_with())
    result = scrub("Reach me at 555-0142 sometime.")  # 7-digit local: escalates
    assert result.escalations
    LlmExtractor(client).extract(result.text, result.escalations)
    first, second = client.prompts
    assert FLAGGED not in first and "low_confidence" not in first
    assert flagged_lines(second) == [("555-0142", 12, 20)]
    assert "low_confidence" in second


def test_scrub_cascade_adds_and_redacts_llm_entities():
    client = FakeClient(reply_with(("NAME", "Alma Quimby"), ("NAME", "Otto Fenwick")))
    result = scrub(NOTE, stage2=LlmExtractor(client))
    assert "Alma Quimby" not in result.redacted
    assert "Otto Fenwick" not in result.redacted
    assert "[EMAIL_1]" in result.redacted  # stage-1 detection intact
    stages = {e.stage for e in result.entities}
    assert stages == {Stage.RULES, Stage.LLM}


def test_stage1_wins_overlaps():
    client = FakeClient(reply_with(("OTHER_UNIQUE_ID", "test@example.com")))
    result = scrub(NOTE, stage2=LlmExtractor(client))
    [email] = [e for e in result.entities if e.text == "test@example.com"]
    assert email.type is EntityType.EMAIL
    assert email.stage is Stage.RULES


def test_containing_extraction_supersedes_stage1_fragment():
    # Stage 1 caught only "example.com" of an identifying phrase; keeping the
    # fragment would leak the rest, so the fuller stage-2 span replaces it
    # (ADR 0002 amendment: containment supersedes).
    client = FakeClient(reply_with(("OTHER_UNIQUE_ID", "Contact test@example.com")))
    result = scrub(NOTE, stage2=LlmExtractor(client))
    [phrase] = [e for e in result.entities if e.text == "Contact test@example.com"]
    assert phrase.stage is Stage.LLM
    assert not any(e.text == "test@example.com" for e in result.entities)
    assert "Contact test@example.com" not in result.redacted


def test_partially_overlapping_extraction_merges_into_union():
    # "Contact test@example" overlaps the EMAIL entity without containing it.
    # Dropping it would leak "Contact "; the union is redacted under the
    # stage-1 entity's type, confidence and stage.
    client = FakeClient(reply_with(("OTHER_UNIQUE_ID", "Contact test@example")))
    result = scrub(NOTE, stage2=LlmExtractor(client))
    [union] = [e for e in result.entities if e.text == "Contact test@example.com"]
    assert union.type is EntityType.EMAIL
    assert union.stage is Stage.RULES
    assert not any(e.text == "test@example.com" for e in result.entities)
    assert result.redacted.endswith("[EMAIL_1].")
    assert "Contact" not in result.redacted


class FixedStage2:
    def __init__(self, *entities):
        self.entities = entities

    def extract(self, text, escalations=()):
        return self.entities


def llm(text, snippet, etype=EntityType.OTHER_UNIQUE_ID):
    start = text.index(snippet)
    return Entity(etype, start, start + len(snippet), snippet, 0.85, Stage.LLM)


def rules(text, snippet, etype, conf=0.9):
    start = text.index(snippet)
    return Entity(etype, start, start + len(snippet), snippet, conf, Stage.RULES)


def stage1_result(text, *entities):
    redacted, placeholders = apply_redactions(text, entities)
    return ScrubResult(text, redacted, tuple(entities), (), placeholders)


def test_partial_stage2_overlap_redacts_phone_extension():
    text = "Call 555-0142 ext 22 today."
    base = stage1_result(text, rules(text, "555-0142", EntityType.PHONE))
    assert base.redacted == "Call [PHONE_1] ext 22 today."
    result = apply_stage2(base, FixedStage2(llm(text, "0142 ext 22", EntityType.PHONE)))
    assert result.redacted == "Call [PHONE_1] today."
    [phone] = result.entities
    assert phone.type is EntityType.PHONE
    assert (phone.text, phone.stage) == ("555-0142 ext 22", Stage.RULES)


def test_stage2_span_bridging_two_entities_merges_them():
    text = "IDs AB-12 and CD-34 here."
    base = stage1_result(
        text,
        rules(text, "AB-12", EntityType.ACCOUNT_NUMBER, 0.85),
        rules(text, "CD-34", EntityType.MRN, 0.95),
    )
    result = apply_stage2(base, FixedStage2(llm(text, "12 and CD")))
    [union] = result.entities
    assert union.text == "AB-12 and CD-34"
    assert union.type is EntityType.MRN  # best-confidence stage-1 entity
    assert result.redacted == "IDs [MRN_1] here."


def test_stage2_span_inside_stage1_entity_adds_nothing():
    text = "Call 555-0142 today."
    base = stage1_result(text, rules(text, "555-0142", EntityType.PHONE))
    result = apply_stage2(base, FixedStage2(llm(text, "0142")))
    assert result.entities == base.entities
    assert result.redacted == base.redacted


def test_overlapping_stage2_spans_merge_with_each_other():
    text = "He worked at the old mill on Pine Road."
    base = stage1_result(text)
    result = apply_stage2(
        base, FixedStage2(llm(text, "the old mill"), llm(text, "mill on Pine Road"))
    )
    [union] = result.entities
    assert union.text == "the old mill on Pine Road"
    assert result.redacted == "He worked at [OTHER_UNIQUE_ID_1]."


def test_stage2_union_never_unredacts():
    text = "Call 555-0142 ext 22, fax 555-0199."
    base = stage1_result(
        text,
        rules(text, "555-0142", EntityType.PHONE),
        rules(text, "555-0199", EntityType.FAX),
    )
    result = apply_stage2(base, FixedStage2(llm(text, "0142 ext 22, fax 555")))
    covered = {i for e in result.entities for i in range(e.start, e.end)}
    for e in base.entities:
        assert set(range(e.start, e.end)) <= covered
    assert result.redacted == "Call [PHONE_1]."


def test_confirmed_escalation_is_resolved():
    text = "Reach me at 555-0142 sometime."
    client = FakeClient(reply_with(("PHONE", "555-0142")))
    result = scrub(text, stage2=LlmExtractor(client))
    assert result.escalations == ()
    assert "555-0142" not in result.redacted


def test_unconfirmed_escalation_stays_escalated():
    text = "Reach me at 555-0142 sometime."
    client = FakeClient(reply_with())
    before = scrub(text)
    after = scrub(text, stage2=LlmExtractor(client))
    assert after.escalations == before.escalations
    assert "555-0142" not in after.redacted  # fail-closed redaction kept


HEADER = "Patient: Alma Quimby\nSeen today."
VISIBLE = ScrubConfig(redact_escalated=False)


def test_partly_confirmed_escalation_stays_escalated_when_not_redacted():
    # Regression: with redact_escalated=False the escalated name is not
    # redacted by stage 1. Stage 2 returns only "Quimby", so "Alma" stays
    # visible; the escalation must stay in the review queue, not be resolved
    # because one extraction overlapped it.
    before = scrub(HEADER, VISIBLE)
    [esc] = before.escalations
    assert esc.text == "Alma Quimby"
    assert before.entities == ()
    after = apply_stage2(before, FixedStage2(llm(HEADER, "Quimby", EntityType.NAME)), VISIBLE)
    assert after.redacted == "Patient: Alma [NAME_1]\nSeen today."
    assert after.escalations == before.escalations


def test_fully_confirmed_escalation_is_resolved_when_not_redacted():
    before = scrub(HEADER, VISIBLE)
    after = apply_stage2(before, FixedStage2(llm(HEADER, "Alma Quimby", EntityType.NAME)), VISIBLE)
    assert after.redacted == "Patient: [NAME_1]\nSeen today."
    assert after.escalations == ()


@pytest.mark.parametrize(
    "snippets",
    [
        ("Alma Q", "Quimby"),  # overlapping: merged into one entity
        ("Alma ", "Quimby"),  # back to back: two entities, no gap
    ],
)
def test_stage2_spans_that_together_cover_an_escalation_resolve_it(snippets):
    before = scrub(HEADER, VISIBLE)
    added = [llm(HEADER, s, EntityType.NAME) for s in snippets]
    after = apply_stage2(before, FixedStage2(*added), VISIBLE)
    assert "Alma" not in after.redacted and "Quimby" not in after.redacted
    assert after.escalations == ()


def test_escalation_with_an_uncovered_character_stays_escalated():
    # "Alma" and "Quimby" leave the space between them visible: every
    # character must be covered for the escalation to leave the queue.
    before = scrub(HEADER, VISIBLE)
    added = [llm(HEADER, s, EntityType.NAME) for s in ("Alma", "Quimby")]
    after = apply_stage2(before, FixedStage2(*added), VISIBLE)
    assert after.redacted == "Patient: [NAME_1] [NAME_2]\nSeen today."
    assert after.escalations == before.escalations


def test_apply_stage2_no_extractions_returns_input():
    result = scrub(NOTE)
    assert apply_stage2(result, LlmExtractor(FakeClient(reply_with()))) is result


def test_evaluate_with_stage2_lifts_name_recall():
    # A perfect-oracle stage 2: echo the gold NAME/GEO spans back.
    from localscrub.corpus import generate_corpus

    notes = generate_corpus(10, seed=21)
    gold = {
        note.text: [
            (s.type, s.text)
            for s in note.spans
            if s.type in (EntityType.NAME, EntityType.GEO_SUBDIVISION)
        ]
        for note in notes
    }

    class Oracle:
        confidence = 0.85

        def extract(self, text, escalations=()):
            entities = []
            for etype, snippet in gold[text]:
                start = 0
                while (start := text.find(snippet, start)) != -1:
                    entities.append(
                        Entity(etype, start, start + len(snippet), snippet, 0.85, Stage.LLM)
                    )
                    start += len(snippet)
            deduped = []
            for e in sorted(entities, key=lambda e: (e.start - e.end, e.start)):
                if not any(e.start < a.end and a.start < e.end for a in deduped):
                    deduped.append(e)
            return tuple(sorted(deduped, key=lambda e: e.start))

    baseline = evaluate(notes)
    cascade = evaluate(notes, stage2=Oracle())
    # stage 1 alone finds only label-anchored names
    assert baseline.relaxed.get(EntityType.NAME) is None or (
        baseline.relaxed[EntityType.NAME].recall < 0.5
    )
    assert cascade.relaxed[EntityType.NAME].recall == 1.0
    assert cascade.redaction_recall > baseline.redaction_recall


def test_evaluate_survives_llm_failure_and_counts_it():
    # An LLM that dies on every request must cost the cascade its stage-2
    # lift, never the whole run.
    from localscrub.corpus import generate_corpus

    class DeadLlm:
        confidence = 0.85

        def extract(self, text, escalations=()):
            raise OllamaError("boom")

    notes = generate_corpus(3, seed=21)
    with pytest.warns(RuntimeWarning, match="scored without it"):
        report = evaluate(notes, stage2=DeadLlm())
    assert report.llm_failures == 3
    assert report.notes == 3
    assert report.to_dict() == evaluate(notes).to_dict() | {"llm_failures": 3}
    assert "scored without stage 2" in report.format_table()


def test_evaluate_retries_transient_llm_failure():
    from localscrub.corpus import generate_corpus

    class FlakyLlm:
        confidence = 0.85

        def __init__(self):
            self.calls = 0

        def extract(self, text, escalations=()):
            self.calls += 1
            if self.calls == 1:
                raise OllamaError("transient")
            return ()

    report = evaluate(generate_corpus(3, seed=21), stage2=FlakyLlm())
    assert report.llm_failures == 0


# --- PHI never reaches error text ------------------------------------------

MARKER = "Zelda Quimbleton 1947-03-09"  # made up; must never show in error text
MARKED_NOTE = f"Pt {MARKER} seen today, MRN 55501234."


def assert_no_marker(exc):
    for shown in (str(exc), repr(exc), repr(exc.args)):
        assert MARKER not in shown
        assert "Quimbleton" not in shown
    # nothing in the chain may carry it either (e.g. JSONDecodeError.doc)
    assert exc.__cause__ is None
    assert exc.__context__ is None or exc.__suppress_context__


@pytest.mark.parametrize(
    "reply",
    [
        f'Sure! The names are "{MARKER}" and more',  # not JSON at all
        f'{{"entities": [{{"type": "NAME", "text": "{MARKER}',  # truncated, no complete item
        json.dumps({MARKER: "NAME"}),  # wrong keys: the key itself is note text
        json.dumps([{"type": "NAME", "text": MARKER}]),  # bare list
        json.dumps(MARKER),  # bare string
        json.dumps({"entities": {"text": MARKER}}),  # entities not a list
    ],
)
def test_malformed_reply_error_text_holds_no_note_text(reply):
    with pytest.raises(OllamaError, match="stage-2 reply") as info:
        LlmExtractor(FakeClient(reply)).extract(MARKED_NOTE)
    assert_no_marker(info.value)
    assert f"{len(reply)}" in str(info.value)  # length is a safe, useful fact
    # the raw reply stays available for debugging, off the message
    assert info.value.reply == reply


def test_not_json_error_reports_position():
    with pytest.raises(OllamaError, match=re.escape("Expecting value (char 0 of 8)")) as info:
        LlmExtractor(FakeClient("not json")).extract(NOTE)
    assert info.value.reply == "not json"


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body


def _client_with(monkeypatch, outcome):
    import urllib.request

    from localscrub.llm import OllamaClient

    def fake_urlopen(request, timeout):
        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(outcome)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return OllamaClient(model="fake-model", host="http://localhost:1")


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (b'{"oops": "' + MARKER.encode() + b'"', "not JSON"),  # cut-off echo of the prompt
        (MARKER.encode() + b"\x80\xff", "not valid text"),  # broken UTF-8
        (json.dumps([MARKER]).encode(), "JSON list"),
        (json.dumps({"error": MARKER}).encode(), "keys ['error']"),
    ],
)
def test_ollama_bad_body_error_text_holds_no_body(monkeypatch, outcome, expected):
    client = _client_with(monkeypatch, outcome)
    with pytest.raises(OllamaError, match=re.escape(expected)) as info:
        client.generate(MARKED_NOTE)
    assert_no_marker(info.value)


def test_ollama_http_error_body_is_not_echoed(monkeypatch):
    import io
    import urllib.error

    body = json.dumps({"error": f"cannot process prompt: {MARKER}"}).encode()
    http_error = urllib.error.HTTPError(
        "http://localhost:1/api/generate", 500, "Internal Server Error", {}, io.BytesIO(body)
    )
    client = _client_with(monkeypatch, http_error)
    with pytest.raises(OllamaError, match="HTTP 500") as info:
        client.generate(MARKED_NOTE)
    assert "fake-model" in str(info.value)
    assert_no_marker(info.value)


def test_evaluate_warning_holds_no_note_text():
    from localscrub.corpus import SyntheticNote

    note = SyntheticNote(id="z", note_type="test", text=MARKED_NOTE, spans=())
    bad_reply = f'{{"entities": [{{"type": "NAME", "text": "{MARKER}'
    with pytest.warns(RuntimeWarning, match="scored without it") as record:
        report = evaluate([note], stage2=LlmExtractor(FakeClient(bad_reply)))
    assert report.llm_failures == 1
    for warning in record:
        assert MARKER not in str(warning.message)
        assert "Quimbleton" not in str(warning.message)


@pytest.mark.parametrize(
    ("host", "loopback"),
    [
        ("http://localhost:11434", True),
        ("http://LOCALHOST.:11434", True),
        ("http://127.0.0.1:11434", True),
        ("http://127.8.9.10", True),
        ("http://[::1]:11434", True),
        ("http://192.0.2.10:11434", False),  # RFC 5737
        ("https://gpu-box.example.org", False),
        ("http://localhost.example.org", False),
        ("http://0.0.0.0:11434", False),
    ],
)
def test_is_loopback_host_decides_from_the_text_alone(host, loopback):
    from localscrub.llm import is_loopback_host

    assert is_loopback_host(host) is loopback


# --- long notes in windows (ADR 0002 amendment) ------------------------------

# sha256 of the prompts the single-call extractor sent before windows existed
# (captured from the code at a14438c); published results depend on them
SINGLE_CALL_PROMPTS = {
    NOTE: "8b851a0e097d3d5bc53cdadafab145150b8371e5f84261c7370519cd7fc27860",
    "Reach me at 555-0142 sometime.": (
        "b1089ab85b552a4119fb5748b53cd0b0f1f1a0a69c6356174f57aecfa00d8c8d"
    ),
}
WIDTH = 60  # characters per made-up note line, before the line break


def line(i, body="vitals stable, plan unchanged, follow up in clinic"):
    """Line ``i`` of a made-up note: a unique label, then ``body``, padded to WIDTH."""
    return f"L{i:04d} {body}".ljust(WIDTH)[:WIDTH]


def note_of(rows, eol="\n"):
    return "".join(f"{row}{eol}" for row in rows)


def rows_of(count):
    return [line(i) for i in range(count)]


def document_of(prompt):
    _, sep, document = prompt.partition("\nDocument:\n")
    assert sep and document.endswith("\n")
    return document[:-1]


class WindowFake:
    """Answers each window from its document; can report server counts like Ollama.

    ``second`` and ``second_info``, when given, replace ``answer`` and
    ``info`` for prompts that list flagged spans (the second pass).
    """

    def __init__(self, answer=None, info=None, *, second=None, second_info=None):
        self.answer = answer or (lambda document: [])
        self.info = info
        self.second = second
        self.second_info = second_info
        self.prompts = []
        self.kwargs = []
        self.last_info = None

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        self.kwargs.append(kwargs)
        document = document_of(prompt)
        flagged = FLAGGED in prompt
        answer = self.second if flagged and self.second else self.answer
        info = self.second_info if flagged and self.second_info else self.info
        self.last_info = info(document) if info else None
        return reply_with(*answer(document))

    def documents(self):
        return [document_of(p) for p in self.prompts]


def spans_of(note, documents):
    """(start, end) of each window in ``note``; the line labels make each one unique."""
    spans = []
    for document in documents:
        start = note.index(document)
        assert note.find(document, start + 1) == -1
        spans.append((start, start + len(document)))
    return spans


def assert_covers(note, spans):
    covered = set()
    for start, end in spans:
        covered.update(range(start, end))
    assert covered == set(range(len(note)))


@pytest.mark.parametrize("text", list(SINGLE_CALL_PROMPTS))
def test_short_note_prompts_are_unchanged(text):
    # The first call never lists flagged spans. A flagged span the (empty)
    # reply did not cover is asked in a second call, which sends exactly the
    # prompt the single-call extractor sent.
    result = scrub(text)
    client = WindowFake()
    extractor = LlmExtractor(client)
    extractor.extract(result.text, result.escalations)
    flagged = len(result.escalations)
    assert client.prompts[0] == extraction_prompt(text)
    assert len(client.prompts) == 1 + bool(flagged)
    assert hashlib.sha256(client.prompts[-1].encode()).hexdigest() == SINGLE_CALL_PROMPTS[text]
    for kwargs in client.kwargs:
        assert kwargs.pop("schema")
        assert kwargs == {"seed": 0, "temperature": 0.0, "num_ctx": 8192, "num_predict": 4096}
    assert extractor.last_stats == ExtractionStats(
        0, 0, 0, 0, windows=1, calls=1 + bool(flagged), flagged=flagged, rechecked=flagged
    )


def test_single_window_threshold_in_characters():
    extractor = LlmExtractor(WindowFake())
    assert extractor.window_chars == 6492
    text = ("word " * 2000)[: extractor.window_chars]
    extractor.extract(text)
    assert len(extractor.client.prompts) == 1
    extractor.client = WindowFake()
    extractor.extract(text + "s")
    assert len(extractor.client.prompts) == 2
    # a flagged span's prompt line counts against the same budget: the second
    # pass needs two windows, and reads only the one that holds the span
    extractor.client = WindowFake()
    extractor.extract(text, [Escalation(0, 4, "word", "low_confidence", ())])
    first, second = extractor.client.documents()
    assert first == text
    assert text.startswith(second) and len(second) < len(text)
    stats = extractor.last_stats
    assert (stats.windows, stats.calls, stats.rechecked) == (1, 2, 1)
    # a smaller chars_per_token is more cautious
    assert LlmExtractor(WindowFake(), chars_per_token=1.5).window_chars < 6492


def test_long_note_windows_cover_every_character():
    note = note_of(rows_of(400))  # 24,400 characters
    client = WindowFake()
    extractor = LlmExtractor(client)
    extractor.extract(note)
    documents = client.documents()
    assert len(documents) > 3
    spans = spans_of(note, documents)
    assert_covers(note, spans)
    for (s1, e1), (s2, e2) in zip(spans, spans[1:], strict=False):
        assert s1 < s2 < e1 < e2  # in order, and overlapping
        assert note[e1 - 1] == "\n" and note[s2 - 1] == "\n"  # cut at line breaks
    assert all(len(d) <= extractor.window_chars for d in documents)
    stats = extractor.last_stats
    assert stats.windows == stats.calls == len(documents)


def test_identifier_across_a_window_boundary_is_found_once():
    rows = rows_of(200)
    probe = WindowFake()
    LlmExtractor(probe).extract(note_of(rows))
    first_end = spans_of(note_of(rows), probe.documents())[0][1]
    k = first_end // (WIDTH + 1) - 1  # the last line of window 1
    # same line lengths, so the cuts stay where they were
    rows[k] = f"L{k:04d} lives at".ljust(WIDTH - len("12 Alder St")) + "12 Alder St"
    rows[k + 1] = f"Cedar Vale, L{k + 1:04d}".ljust(WIDTH)
    note = note_of(rows)

    def answer(document):
        if "12 Alder St\nCedar Vale" in document:
            return [("GEO_SUBDIVISION", "12 Alder St Cedar Vale")]
        return [("GEO_SUBDIVISION", "12 Alder St")] if "12 Alder St" in document else []

    client = WindowFake(answer)
    entities = LlmExtractor(client).extract(note)
    first, second = client.documents()[:2]
    assert first.endswith("12 Alder St\n") and "Cedar Vale" not in first
    assert "12 Alder St\nCedar Vale" in second
    [entity] = entities
    assert (entity.start, entity.text) == (note.index("12 Alder"), "12 Alder St\nCedar Vale")


def test_snippet_from_one_window_redacts_its_occurrence_in_another():
    rows = rows_of(400)
    rows[2] = line(2, "seen with Zorvak Pellam today")
    rows[390] = line(390, "Zorvak Pellam called back")
    note = note_of(rows)
    client = WindowFake(lambda d: [("NAME", "Zorvak Pellam")] if "L0000" in d else [])
    extractor = LlmExtractor(client)
    entities = extractor.extract(note)
    documents = client.documents()
    assert len(documents) >= 3
    assert rows[390] in documents[-1] and rows[390] not in documents[0]
    assert [e.start for e in entities] == [note.index("Zorvak"), note.rindex("Zorvak")]
    assert extractor.last_stats.items == extractor.last_stats.located == 1


def test_escalations_go_to_the_windows_that_hold_them():
    note = note_of(rows_of(300))
    hints = []
    for i in range(3, 300, 7):  # each spans a line break, like a wrapped name
        start = i * (WIDTH + 1) + 50
        hints.append(Escalation(start, start + 20, note[start : start + 20], "low_confidence", ()))
    client = WindowFake()  # covers nothing, so every flagged span goes to the second pass
    extractor = LlmExtractor(client)
    extractor.extract(note, hints)
    first_pass = extractor.last_stats.windows
    assert not any(FLAGGED in p for p in client.prompts[:first_pass])
    prompts = client.prompts[first_pass:]
    spans = spans_of(note, [document_of(p) for p in prompts])
    assert len(spans) > 2
    assert_covers(note, spans)  # a flagged span every 7 lines: every window is read
    for (s, e), prompt in zip(spans, prompts, strict=True):
        listed = [h for h in hints if f"(chars {h.start - s}-{h.end - s}, " in prompt]
        assert listed == [h for h in hints if s <= h.start and h.end <= e]
        for h in listed:  # window-relative offsets point at the flagged text
            assert note[s:e][h.start - s : h.end - s] == h.text
    # no cut falls inside a flagged span, so each is seen whole somewhere
    for _, end in spans[:-1]:
        assert not any(h.start < end < h.end for h in hints)
    stats = extractor.last_stats
    assert (stats.flagged, stats.rechecked) == (len(hints), len(hints))
    assert stats.calls == first_pass + len(prompts)


def test_cut_reply_is_redone_in_smaller_windows():
    rows = rows_of(100)  # 6,100 characters: one window by the budget
    rows[5] = line(5, "seen by Otto Fenwick")
    rows[95] = line(95, "Alma Quimby signed")
    note = note_of(rows)

    def answer(document):
        if document == note:  # the cut reply; it must not be used
            return [("OTHER_UNIQUE_ID", "plan unchanged")]
        return [("NAME", n) for n in ("Otto Fenwick", "Alma Quimby") if n in document]

    def info(document):
        if document == note:
            return GenerationInfo(done_reason="length", prompt_eval_count=3100, eval_count=4096)
        # a prompt that uses all the room beside the reply reserve still fits
        return GenerationInfo(done_reason="stop", prompt_eval_count=4096, eval_count=40)

    client = WindowFake(answer, info)
    extractor = LlmExtractor(client)
    entities = extractor.extract(note)
    assert [e.text for e in entities] == ["Otto Fenwick", "Alma Quimby"]
    documents = client.documents()
    assert documents[0] == note
    assert_covers(note, spans_of(note, documents[1:]))
    stats = extractor.last_stats
    assert stats.windows == len(documents) - 1 >= 2
    assert stats.calls == len(documents)


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        (GenerationInfo(done_reason="stop", prompt_eval_count=8192), "prompt took 8192 tokens"),
        (GenerationInfo(done_reason="length"), "reply stopped at the token limit"),
    ],
    ids=["prompt-cut", "reply-cut"],
)
def test_window_that_never_fits_fails_closed_without_note_text(report, expected):
    rows = rows_of(30)
    for i in (3, 14, 27):
        rows[i] = line(i, MARKER)
    client = WindowFake(lambda d: [("NAME", MARKER)], info=lambda d: report)
    extractor = LlmExtractor(client)
    with pytest.raises(OllamaError, match=expected) as info:
        extractor.extract(note_of(rows))
    assert_no_marker(info.value)
    assert "after 2 splits (max_splits 2)" in str(info.value)
    assert re.search(r"on a \d+-character window", str(info.value))
    assert len(client.prompts) == 3  # the note, then half of it, then a quarter
    assert extractor.last_stats is None


def test_stats_sum_over_windows():
    note = note_of(rows_of(300))

    def answer(document):
        label = re.search(r"L\d{4}", document).group()  # differs per window
        return [("OTHER_UNIQUE_ID", label), ("NAME", "Nobody Atall"), ("BANANA", "x")]

    client = WindowFake(answer)
    extractor = LlmExtractor(client)
    extractor.extract(note)
    n = len(client.prompts)
    assert n > 1
    assert extractor.last_stats == ExtractionStats(3 * n, n, n, n, windows=n, calls=n)


def test_window_offsets_exact_with_crlf_and_unicode():
    bodies = ["Straße İzmir ßß café", "José Peña 😀 naïve", "plan unchanged, ölçü"]
    rows = [line(i, bodies[i % 3]) for i in range(300)]
    rows[4] = line(4, "seen by Jürgen Weiß")
    rows[280] = line(280, "JÜRGEN WEISS called")
    note = note_of(rows, eol="\r\n")
    client = WindowFake(lambda d: [("NAME", "Jürgen Weiß")] if "L0004" in d else [])
    entities = LlmExtractor(client).extract(note)
    assert [(e.start, e.text) for e in entities] == [
        (note.index("Jürgen"), "Jürgen Weiß"),
        (note.index("JÜRGEN"), "JÜRGEN WEISS"),
    ]
    for e in entities:
        assert note[e.start : e.end] == e.text
    spans = spans_of(note, client.documents())
    assert len(spans) > 1
    assert_covers(note, spans)
    for start, end in spans:  # no window starts or ends between CR and LF
        assert note[start - 1 : start + 1] != "\r\n" or start == 0
        assert note[end - 1 : end + 1] != "\r\n"


def test_too_small_context_is_a_numbers_only_error():
    with pytest.raises(OllamaError, match="num_ctx 4096 leaves 0 characters") as info:
        LlmExtractor(WindowFake(), num_ctx=4096).extract(MARKED_NOTE)
    assert_no_marker(info.value)


def test_ollama_client_exposes_counts_and_stop_reason(monkeypatch):
    body = {
        "response": "{}",
        "done": True,
        "done_reason": "length",
        "prompt_eval_count": 812,
        "eval_count": 4096,
    }
    client = _client_with(monkeypatch, json.dumps(body).encode())
    assert client.last_info is None
    assert client.generate("made-up prompt") == "{}"
    assert client.last_info == GenerationInfo("length", 812, 4096)


def test_ollama_client_ignores_odd_report_types(monkeypatch):
    body = {"response": "{}", "done_reason": 7, "prompt_eval_count": True, "eval_count": "9"}
    client = _client_with(monkeypatch, json.dumps(body).encode())
    client.generate("made-up prompt")
    assert client.last_info == GenerationInfo(None, None, None)


def test_ollama_client_clears_report_when_a_request_fails(monkeypatch):
    client = _client_with(monkeypatch, OSError("connection refused"))
    client.last_info = GenerationInfo("stop", 10, 2)
    with pytest.raises(OllamaError):
        client.generate("made-up prompt")
    assert client.last_info is None


# --- flagged spans in a second call (ADR 0002 amendment) ---------------------

HEADER_NOTE = (
    "Patient: Alma Quimby\nSeen today for cough. Call 555-0142 if worse.\n\nOtto Fenwick, MD\n"
)


def header_escalations():
    escalations = scrub(HEADER_NOTE).escalations
    assert [e.text for e in escalations] == ["Alma Quimby", "555-0142"]
    return escalations


def answers(*entities):
    return lambda document: list(entities)


def test_first_prompt_never_lists_flagged_spans():
    escalations = header_escalations()
    client = WindowFake()
    extractor = LlmExtractor(client)
    extractor.extract(HEADER_NOTE, escalations)
    first, second = client.prompts
    assert first == extraction_prompt(HEADER_NOTE)
    assert FLAGGED not in first
    assert second == extraction_prompt(HEADER_NOTE, escalations)
    assert extractor.last_stats == ExtractionStats(
        0, 0, 0, 0, windows=1, calls=2, flagged=2, rechecked=2
    )


def test_no_second_call_when_the_first_reply_covers_every_flagged_span():
    # "0142" only overlaps the flagged "555-0142": that is enough, as in apply_stage2
    first = answers(("NAME", "Alma Quimby"), ("PHONE", "0142"), ("NAME", "Otto Fenwick"))
    client = WindowFake(first)
    extractor = LlmExtractor(client)
    entities = extractor.extract(HEADER_NOTE, header_escalations())
    assert len(client.prompts) == 1
    assert [e.text for e in entities] == ["Alma Quimby", "0142", "Otto Fenwick"]
    assert extractor.last_stats == ExtractionStats(
        3, 3, 0, 0, windows=1, calls=1, flagged=2, rechecked=0
    )


def test_second_call_lists_only_the_uncovered_spans_and_results_are_united():
    client = WindowFake(
        answers(("NAME", "Alma Quimby"), ("NAME", "Otto Fenwick")),
        second=answers(("PHONE", "555-0142")),
    )
    extractor = LlmExtractor(client)
    entities = extractor.extract(HEADER_NOTE, header_escalations())
    first, second = client.prompts
    assert FLAGGED not in first
    assert flagged_lines(second) == [("555-0142", 48, 56)]
    assert document_of(second) == HEADER_NOTE  # a short note: the whole note again
    assert [e.text for e in entities] == ["Alma Quimby", "555-0142", "Otto Fenwick"]
    assert extractor.last_stats == ExtractionStats(
        3, 3, 0, 0, windows=1, calls=2, flagged=2, rechecked=1
    )


@pytest.mark.parametrize(
    "second", [(), (("NAME", "Otto Fenwick"),), (("NAME", "Fenwick"),)], ids=repr
)
def test_second_reply_that_adds_nothing_changes_nothing(second):
    first = answers(("NAME", "Otto Fenwick"))
    alone = LlmExtractor(WindowFake(first)).extract(HEADER_NOTE)
    client = WindowFake(first, second=answers(*second))
    assert LlmExtractor(client).extract(HEADER_NOTE, header_escalations()) == alone
    assert len(client.prompts) == 2


def test_flagged_block_no_longer_hides_the_signature():
    # The 0.3.0 regression: with the flagged block in its only prompt, the
    # model confirmed the flagged header name and stopped listing other
    # names, mostly the clinician's signature. This fake answers the same
    # way; the signature must still be found.
    [name, _] = header_escalations()
    client = WindowFake(answers(("NAME", "Otto Fenwick")), second=answers(("NAME", "Alma Quimby")))
    entities = LlmExtractor(client).extract(HEADER_NOTE, [name])
    assert [e.text for e in entities] == ["Alma Quimby", "Otto Fenwick"]
    # what the fake answers to the only prompt 0.3.0 sent: no signature
    old_reply = client.generate(extraction_prompt(HEADER_NOTE, [name]))
    assert json.loads(old_reply) == {"entities": [{"type": "NAME", "text": "Alma Quimby"}]}


def test_apply_stage2_resolves_what_the_second_pass_confirms():
    client = WindowFake(answers(("NAME", "Otto Fenwick")), second=answers(("NAME", "Alma Quimby")))
    result = scrub(HEADER_NOTE, stage2=LlmExtractor(client))
    # both flagged spans were asked in the second call
    assert [t for t, _, _ in flagged_lines(client.prompts[1])] == ["Alma Quimby", "555-0142"]
    # confirmed by the second pass: resolved; covered by neither: still escalated
    assert [e.text for e in result.escalations] == ["555-0142"]
    for value in ("Alma Quimby", "555-0142", "Otto Fenwick"):
        assert value not in result.redacted  # the unconfirmed phone stays redacted


def test_second_pass_reads_only_the_windows_with_an_uncovered_span():
    rows = rows_of(400)
    rows[2] = line(2, "seen with Zorvak Pellam today")
    note = note_of(rows)
    covered = note.index("Zorvak Pellam")
    k = note.index(line(250)) + 6  # "vitals stable" on line 250
    hints = [
        Escalation(covered, covered + 13, "Zorvak Pellam", "low_confidence", ()),
        Escalation(k, k + 13, note[k : k + 13], "low_confidence", ()),
    ]
    assert hints[1].text == "vitals stable"
    client = WindowFake(lambda d: [("NAME", "Zorvak Pellam")] if "Zorvak" in d else [])
    extractor = LlmExtractor(client)
    entities = extractor.extract(note, hints)
    stats = extractor.last_stats
    assert stats.windows > 3
    second = client.prompts[stats.windows :]
    assert 1 <= len(second) <= 2  # 2 only if the span sits in an overlap
    for prompt in second:
        document = document_of(prompt)
        s = note.index(document)
        # only the uncovered span, at window-relative offsets
        assert flagged_lines(prompt) == [("vitals stable", k - s, k - s + 13)]
        assert document[k - s : k - s + 13] == "vitals stable"
    assert [e.text for e in entities] == ["Zorvak Pellam"]
    assert (stats.calls, stats.flagged, stats.rechecked) == (stats.windows + len(second), 2, 1)


def test_cut_reply_in_the_second_pass_is_redone_in_smaller_windows():
    rows = rows_of(100)  # 6,100 characters: one window by the budget
    rows[3] = line(3, "seen with Alma Quimby")
    rows[95] = line(95, "Otto Fenwick signed")
    note = note_of(rows)
    start = note.index("Alma Quimby")
    hint = Escalation(start, start + 11, "Alma Quimby", "low_confidence", ())

    def cut_whole_note(document):
        if document == note:
            return GenerationInfo(done_reason="length", prompt_eval_count=3100, eval_count=4096)
        return GenerationInfo(done_reason="stop", prompt_eval_count=2000, eval_count=40)

    client = WindowFake(
        answers(("NAME", "Otto Fenwick")),
        second=lambda d: [("NAME", "Alma Quimby")] if "Alma Quimby" in d else [],
        second_info=cut_whole_note,
    )
    extractor = LlmExtractor(client)
    entities = extractor.extract(note, [hint])
    assert [e.text for e in entities] == ["Alma Quimby", "Otto Fenwick"]
    first, cut, part = client.documents()  # the half without the span is not read
    assert first == cut == note
    assert note.startswith(part) and len(part) < len(note)
    assert extractor.last_stats == ExtractionStats(
        2, 2, 0, 0, windows=1, calls=3, flagged=1, rechecked=1
    )


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        (GenerationInfo(done_reason="stop", prompt_eval_count=8192), "prompt took 8192 tokens"),
        (GenerationInfo(done_reason="length"), "reply stopped at the token limit"),
    ],
    ids=["prompt-cut", "reply-cut"],
)
def test_second_pass_that_never_fits_fails_closed_without_note_text(report, expected):
    rows = rows_of(30)
    for i in (3, 14, 27):
        rows[i] = line(i, MARKER)
    note = note_of(rows)
    hint = Escalation(6, 19, note[6:19], "low_confidence", ())  # "vitals stable", line 0
    client = WindowFake(answers(("NAME", MARKER)), second_info=lambda d: report)
    extractor = LlmExtractor(client)
    with pytest.raises(OllamaError, match=expected) as info:
        extractor.extract(note, [hint])
    assert_no_marker(info.value)
    assert "after 2 splits (max_splits 2)" in str(info.value)
    assert re.search(r"on a \d+-character window", str(info.value))
    # first pass, then the note, half of it and a quarter, each with the span
    assert len(client.prompts) == 4
    assert all(FLAGGED in p for p in client.prompts[1:])
    assert extractor.last_stats is None
