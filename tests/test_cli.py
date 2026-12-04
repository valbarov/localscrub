import json

import pytest
from typer.testing import CliRunner

from localscrub.cli import app

runner = CliRunner()

NOTE = "Contact test@example.com about MRN: 4859302."


def test_scrub_file_to_stdout(tmp_path):
    src = tmp_path / "note.txt"
    src.write_text(NOTE, encoding="utf-8")
    result = runner.invoke(app, ["scrub", str(src)])
    assert result.exit_code == 0
    assert "[EMAIL_1]" in result.output
    assert "test@example.com" not in result.output


def test_scrub_stdin():
    result = runner.invoke(app, ["scrub"], input=NOTE)
    assert result.exit_code == 0
    assert "[EMAIL_1]" in result.output


def test_json_flag_prints_report():
    result = runner.invoke(app, ["scrub", "--json"], input=NOTE)
    assert result.exit_code == 0
    report = json.loads(result.output)
    assert report["schema_version"] == 1
    assert report["source"] == "<stdin>"
    assert {e["type"] for e in report["entities"]} == {"EMAIL", "MRN"}


def test_out_and_report_files(tmp_path):
    src = tmp_path / "note.txt"
    src.write_text(NOTE, encoding="utf-8")
    out = tmp_path / "clean.txt"
    report = tmp_path / "report.json"
    result = runner.invoke(app, ["scrub", str(src), "--out", str(out), "--report", str(report)])
    assert result.exit_code == 0
    assert "[MRN_1]" in out.read_text(encoding="utf-8")
    assert json.loads(report.read_text(encoding="utf-8"))["source"] == str(src)


def test_report_only_does_not_write_out(tmp_path):
    out = tmp_path / "clean.txt"
    result = runner.invoke(app, ["scrub", "--report-only", "--out", str(out)], input=NOTE)
    assert result.exit_code == 0
    assert not out.exists()
    assert json.loads(result.output)["escalated"] is False


def test_audit_file_written(tmp_path):
    audit = tmp_path / "audit.jsonl"
    result = runner.invoke(app, ["scrub", "--audit", str(audit)], input=NOTE)
    assert result.exit_code == 0
    assert audit.read_text(encoding="utf-8").count("\n") == 2


def test_fail_on_detect_exit_3():
    result = runner.invoke(app, ["scrub", "--fail-on-detect"], input=NOTE)
    assert result.exit_code == 3


def test_fail_on_detect_clean_input_exit_0():
    result = runner.invoke(app, ["scrub", "--fail-on-detect"], input="nothing sensitive")
    assert result.exit_code == 0


def test_missing_file_exit_1(tmp_path):
    result = runner.invoke(app, ["scrub", str(tmp_path / "absent.txt")])
    assert result.exit_code == 1


def test_synth_stdout_jsonl():
    result = runner.invoke(app, ["synth", "-n", "3", "--seed", "1"])
    assert result.exit_code == 0
    lines = [line for line in result.output.splitlines() if line]
    assert len(lines) == 3
    note = json.loads(lines[0])
    assert set(note) == {"id", "note_type", "text", "entities"}
    for entity in note["entities"]:
        assert note["text"][entity["start"] : entity["end"]] == entity["text"]


def test_synth_is_deterministic():
    first = runner.invoke(app, ["synth", "-n", "5", "--seed", "9"])
    second = runner.invoke(app, ["synth", "-n", "5", "--seed", "9"])
    assert first.output == second.output


def test_synth_out_file(tmp_path):
    out = tmp_path / "corpus.jsonl"
    result = runner.invoke(app, ["synth", "-n", "2", "--out", str(out)])
    assert result.exit_code == 0
    assert out.read_text(encoding="utf-8").count("\n") == 2


def test_synth_note_type_filter():
    result = runner.invoke(app, ["synth", "-n", "4", "--note-type", "nursing_note"])
    assert result.exit_code == 0
    lines = [line for line in result.output.splitlines() if line]
    assert {json.loads(line)["note_type"] for line in lines} == {"nursing_note"}


def test_synth_unknown_note_type_exit_2():
    result = runner.invoke(app, ["synth", "--note-type", "radiology"])
    assert result.exit_code == 2


def test_eval_prints_table(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    assert runner.invoke(app, ["synth", "-n", "5", "--out", str(corpus)]).exit_code == 0
    result = runner.invoke(app, ["eval", str(corpus)])
    assert result.exit_code == 0
    assert "| EMAIL |" in result.output
    assert "redaction recall" in result.output


def test_eval_json_report(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    runner.invoke(app, ["synth", "-n", "5", "--out", str(corpus)])
    result = runner.invoke(app, ["eval", str(corpus), "--json"])
    assert result.exit_code == 0
    report = json.loads(result.output)
    assert report["notes"] == 5
    assert "relaxed_overall" in report


def test_eval_missing_corpus_exit_1(tmp_path):
    result = runner.invoke(app, ["eval", str(tmp_path / "absent.jsonl")])
    assert result.exit_code == 1


def test_eval_empty_corpus_exit_1(tmp_path):
    corpus = tmp_path / "empty.jsonl"
    corpus.write_text("", encoding="utf-8")
    result = runner.invoke(app, ["eval", str(corpus)])
    assert result.exit_code == 1


MARKER = "Zelda Quimbleton 1947-03-09"  # made up; must never show on failure


def _malformed_llm(monkeypatch):
    from localscrub.llm import OllamaClient

    def generate(self, prompt, **kwargs):
        # a broken reply that quotes the note, as a real model's would
        return f'{{"entities": [{{"type": "NAME", "text": "{MARKER}'

    monkeypatch.setattr(OllamaClient, "generate", generate)


def test_scrub_llm_failure_prints_no_note_text(monkeypatch, tmp_path):
    _malformed_llm(monkeypatch)
    report = tmp_path / "report.json"
    audit = tmp_path / "audit.jsonl"
    result = runner.invoke(
        app,
        ["scrub", "--llm", "--report", str(report), "--audit", str(audit)],
        input=f"Pt {MARKER} seen today.",
    )
    assert result.exit_code == 1
    assert "stage-2 reply is not schema-shaped" in result.stderr
    for shown in (result.output, result.stdout, result.stderr):
        assert MARKER not in shown
        assert "Quimbleton" not in shown
    assert not report.exists() and not audit.exists()


def test_scrub_llm_reports_unmatched_snippet_count(monkeypatch, tmp_path):
    from localscrub.llm import OllamaClient

    def generate(self, prompt, **kwargs):
        return json.dumps(
            {
                "entities": [
                    {"type": "NAME", "text": "Zelda Quimbleton"},
                    {"type": "NAME", "text": "Z. Quimbleton"},  # paraphrased
                    {"type": "DATE", "text": "9 March 1947"},  # normalized
                    {"type": "NAME", "text": 1947},  # invalid
                ]
            }
        )

    monkeypatch.setattr(OllamaClient, "generate", generate)
    audit = tmp_path / "audit.jsonl"
    result = runner.invoke(app, ["scrub", "--llm", "--audit", str(audit)], input=f"Pt {MARKER}.")
    assert result.exit_code == 0
    assert "stage 2: 2 snippets not found in the text" in result.stderr
    assert "stage 2: 1 invalid item skipped" in result.stderr
    assert "Quimbleton" not in result.stderr and "1947" not in result.stderr
    assert "Quimbleton" not in result.stdout
    assert "Quimbleton" not in audit.read_text(encoding="utf-8")


def test_scrub_llm_all_matched_prints_no_count(monkeypatch):
    from localscrub.llm import OllamaClient

    def generate(self, prompt, **kwargs):
        return json.dumps({"entities": [{"type": "NAME", "text": "Zelda Quimbleton"}]})

    monkeypatch.setattr(OllamaClient, "generate", generate)
    result = runner.invoke(app, ["scrub", "--llm"], input=f"Pt {MARKER}.")
    assert result.exit_code == 0
    assert "stage 2:" not in result.stderr


def test_eval_llm_failure_prints_no_note_text(monkeypatch, tmp_path):
    _malformed_llm(monkeypatch)
    corpus = tmp_path / "corpus.jsonl"
    text = f"Pt {MARKER} seen today."
    corpus.write_text(
        json.dumps({"id": "z", "note_type": "test", "text": text, "entities": []}) + "\n",
        encoding="utf-8",
    )
    with pytest.warns(RuntimeWarning, match="scored without it") as record:
        result = runner.invoke(app, ["eval", str(corpus), "--llm"])
    assert result.exit_code == 0
    assert all(MARKER not in str(w.message) for w in record)
    for shown in (result.output, result.stdout, result.stderr):
        assert MARKER not in shown
        assert "Quimbleton" not in shown
