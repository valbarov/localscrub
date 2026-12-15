import hashlib
import json

import pytest
from typer.testing import CliRunner

from localscrub.cli import app
from localscrub.corpus import asqphi, read_jsonl
from localscrub.corpus.asqphi import Query, build_benchmark, load_queries, locate
from localscrub.entities import EntityType

# Invented records in the ASQ-PHI delimiter format (test-data policy: nothing
# copied from the dataset itself).
RECORDS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Dosing advice for a 61yo man, Otto Quimby, seen at Fernhill Clinic on March 3rd, 2024?",
        (
            ("NAME", "Otto Quimby"),
            ("GEOGRAPHIC_LOCATION", "Fernhill Clinic"),
            ("DATE", "March 3rd, 2024"),
        ),
    ),
    ("Typical side effects of a statin in a 70-year-old woman diagnosed in 2019?", ()),
    (
        "Follow-up plan for Vera Y., treated at WXMC (MRN: WXMC-40117), phone 555-0142?",
        (
            ("NAME", "Vera Y."),
            ("GEOGRAPHIC_LOCATION", "WXMC"),
            ("MEDICAL_RECORD_NUMBER", "WXMC-40117"),
            ("PHONE_NUMBER", "555-0142"),
        ),
    ),
)


def _dump(records) -> str:
    blocks = []
    for text, tags in records:
        lines = ["===QUERY===", text, "===PHI_TAGS==="]
        lines += [json.dumps({"identifier_type": kind, "value": value}) for kind, value in tags]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


@pytest.fixture
def dataset_path(tmp_path):
    path = tmp_path / "synthetic_clinical_queries.txt"
    path.write_text(_dump(RECORDS), encoding="utf-8", newline="\n")
    return path


def test_load_queries_keeps_file_order_and_tags(dataset_path):
    queries = load_queries(dataset_path)
    assert [q.text for q in queries] == [text for text, _ in RECORDS]
    assert [q.tags for q in queries] == [tags for _, tags in RECORDS]


def test_load_queries_reads_crlf_files(dataset_path, tmp_path):
    # a git checkout with autocrlf turns the upstream file into CRLF
    crlf = tmp_path / "crlf.txt"
    crlf.write_bytes(dataset_path.read_bytes().replace(b"\n", b"\r\n"))
    assert load_queries(crlf) == load_queries(dataset_path)


@pytest.mark.parametrize(
    "content",
    [
        "===QUERY===\nA query with no tag section\n",
        "===QUERY===\n\n===PHI_TAGS===\n",
        "===QUERY===\nline one\nline two\n===PHI_TAGS===\n",
        '===QUERY===\nA query\n===PHI_TAGS===\n{"identifier_type": "NAME"}\n',
        '===QUERY===\nA query\n===PHI_TAGS===\n{"identifier_type": "NAME", "value": ""}\n',
        '===QUERY===\nA query\n===PHI_TAGS===\n["NAME", "A"]\n',
        "===QUERY===\nA query\n===PHI_TAGS===\nnot json\n",
    ],
)
def test_malformed_record_raises(tmp_path, content):
    path = tmp_path / "bad.txt"
    path.write_text(content, encoding="utf-8", newline="\n")
    with pytest.raises(ValueError):
        load_queries(path)


def test_gold_spans_slice_exactly_and_are_ordered(dataset_path):
    notes = build_benchmark(dataset_path)
    assert [n.id for n in notes] == ["asq-00000", "asq-00001", "asq-00002"]
    for note in notes:
        for span in note.spans:
            assert note.text[span.start : span.end] == span.text
        assert list(note.spans) == sorted(note.spans, key=lambda s: s.start)
    assert [(s.type, s.text) for s in notes[0].spans] == [
        (EntityType.NAME, "Otto Quimby"),
        (EntityType.GEO_SUBDIVISION, "Fernhill Clinic"),
        (EntityType.DATE, "March 3rd, 2024"),
    ]


def test_hard_negatives_have_no_spans_and_their_own_note_type(dataset_path):
    positive, negative, _ = build_benchmark(dataset_path)
    assert positive.note_type == "asqphi"
    assert negative.note_type == "asqphi-negative"
    assert negative.spans == ()


def test_value_inside_a_longer_value_takes_its_own_occurrence(dataset_path):
    note = build_benchmark(dataset_path)[2]
    by_text = {s.text: s for s in note.spans}
    site, record = by_text["WXMC"], by_text["WXMC-40117"]
    assert site.type is EntityType.GEO_SUBDIVISION
    assert record.type is EntityType.MRN
    assert site.end <= record.start  # the standalone mention, not the MRN prefix
    assert note.text[site.start - 3 : site.start] == "at "


def test_tag_order_does_not_change_the_spans():
    text, tags = RECORDS[2]
    assert locate(Query(text, tags)) == locate(Query(text, tuple(reversed(tags))))


def test_repeated_value_gets_one_span_per_tag():
    text = "Compare notes of Alma R. and Alma R. from the same ward?"
    spans = locate(Query(text, (("NAME", "Alma R."), ("NAME", "Alma R."))))
    assert [(s.start, s.text) for s in spans] == [(17, "Alma R."), (29, "Alma R.")]
    [single] = locate(Query(text, (("NAME", "Alma R."),)))
    assert single.start == 17


def test_typographic_apostrophe_matches_and_the_span_keeps_the_query_text():
    text = "Outcome data for a child seen at Children’s Annex in May?"
    [span] = locate(Query(text, (("GEOGRAPHIC_LOCATION", "Children's Annex"),)))
    assert span.text == "Children’s Annex"
    assert text[span.start : span.end] == span.text


def test_value_missing_from_the_query_raises():
    with pytest.raises(ValueError, match="is not in its query"):
        locate(Query("No identifier here?", (("NAME", "Otto Quimby"),)))
    # one occurrence cannot serve two tags
    with pytest.raises(ValueError, match="is not in its query"):
        locate(Query("Seen by Otto Quimby?", (("NAME", "Otto Quimby"), ("NAME", "Otto Quimby"))))


def test_unknown_identifier_type_raises():
    with pytest.raises(ValueError, match="unknown ASQ-PHI identifier type"):
        locate(Query("Seen by Otto Quimby?", (("NICKNAME", "Otto Quimby"),)))


def test_every_upstream_type_maps_to_a_safe_harbor_type():
    from localscrub.entities import SAFE_HARBOR

    assert len(asqphi.ASQPHI_TO_LOCALSCRUB) == 13
    assert set(asqphi.ASQPHI_TO_LOCALSCRUB.values()) <= set(SAFE_HARBOR)
    assert len(set(asqphi.ASQPHI_TO_LOCALSCRUB.values())) == 13


def test_fetch_verifies_the_pinned_checksum(tmp_path, monkeypatch):
    path = tmp_path / "synthetic_clinical_queries.txt"
    path.write_text("content", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        asqphi.fetch(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(asqphi, "ASQPHI_SHA256", digest)
    assert asqphi.fetch(path) == path


def test_cli_writes_corpus_jsonl(dataset_path, tmp_path):
    out = tmp_path / "asqphi.jsonl"
    result = CliRunner().invoke(app, ["asqphi", "--path", str(dataset_path), "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert list(read_jsonl(out)) == build_benchmark(dataset_path)


def test_cli_reports_a_missing_file(tmp_path):
    result = CliRunner().invoke(app, ["asqphi", "--path", str(tmp_path / "absent.txt")])
    assert result.exit_code == 1
    assert "--fetch" in result.output
