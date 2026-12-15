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


def _counting_llm(monkeypatch):
    from localscrub.llm import OllamaClient

    calls = []

    def generate(self, prompt, **kwargs):
        calls.append(prompt)
        return json.dumps({"entities": []})

    monkeypatch.setattr(OllamaClient, "generate", generate)
    return calls


def test_scrub_llm_says_when_a_note_took_several_windows(monkeypatch):
    calls = _counting_llm(monkeypatch)
    long_note = f"Pt {MARKER} seen today.\n" + "Vitals stable, plan unchanged.\n" * 600
    result = runner.invoke(app, ["scrub", "--llm"], input=long_note)
    assert result.exit_code == 0
    assert len(calls) > 1
    assert f"stage 2: note split into {len(calls)} windows" in result.stderr
    assert "Quimbleton" not in result.stderr


def test_batch_llm_counts_split_notes(monkeypatch, tmp_path):
    calls = _counting_llm(monkeypatch)
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "short.txt").write_text("Pt seen today.", encoding="utf-8")
    long_note = "Vitals stable, plan unchanged.\n" * 600
    (tmp_path / "in" / "long.txt").write_text(long_note, encoding="utf-8")
    out = tmp_path / "out"
    result = runner.invoke(app, ["scrub", str(tmp_path / "in"), "--out-dir", str(out), "--llm"])
    assert result.exit_code == 0, result.stderr
    windows = len(calls) - 1  # the short note took one call
    assert windows > 1
    assert f"stage 2: 1 note split into windows ({windows} windows in total)" in result.stderr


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


# --- error paths: one line on stderr, the documented exit code, no traceback ---


def _one_line_error(result, code):
    assert result.exit_code == code, result.output
    # an unhandled exception would be the exception itself, with a traceback
    assert isinstance(result.exception, SystemExit), result.exception
    lines = [line for line in result.stderr.splitlines() if line.strip()]
    assert len(lines) == 1, result.stderr
    assert "Traceback" not in result.output
    return lines[0]


@pytest.fixture
def note_file(tmp_path):
    src = tmp_path / "note.txt"
    src.write_text(NOTE, encoding="utf-8")
    return src


def test_threshold_below_floor_is_usage_error(note_file):
    line = _one_line_error(runner.invoke(app, ["scrub", str(note_file), "--threshold", "0.3"]), 2)
    assert "--threshold 0.3" in line


def test_eval_threshold_below_floor_is_usage_error(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    runner.invoke(app, ["synth", "-n", "1", "--out", str(corpus)])
    line = _one_line_error(runner.invoke(app, ["eval", str(corpus), "--threshold", "0.3"]), 2)
    assert "--threshold" in line


def test_non_utf8_file_names_offset_and_encoding(tmp_path):
    src = tmp_path / "note.txt"
    src.write_bytes(f"Pt {MARKER} ".encode() + b"\xff\xfe rest")
    line = _one_line_error(runner.invoke(app, ["scrub", str(src)]), 1)
    assert f"byte {len(f'Pt {MARKER} '.encode())}" in line
    assert "--encoding" in line
    assert "Quimbleton" not in line


def test_non_utf8_stdin_is_one_line():
    result = runner.invoke(app, ["scrub"], input=b"MRN: 4859302 \xff\xfe")
    assert "--encoding" in _one_line_error(result, 1)


def test_unknown_encoding_is_usage_error(note_file):
    result = runner.invoke(app, ["scrub", str(note_file), "--encoding", "no-such-codec"])
    assert "--encoding no-such-codec" in _one_line_error(result, 2)


@pytest.mark.parametrize("option", ["--out", "--report", "--audit"])
def test_output_into_missing_folder(note_file, tmp_path, option):
    target = tmp_path / "absent" / "file.txt"
    line = _one_line_error(runner.invoke(app, ["scrub", str(note_file), option, str(target)]), 1)
    assert option in line and "does not exist" in line


def test_output_is_a_directory(note_file, tmp_path):
    result = runner.invoke(app, ["scrub", str(note_file), "--report", str(tmp_path)])
    assert "is a directory" in _one_line_error(result, 1)


def test_missing_input_is_one_line(tmp_path):
    line = _one_line_error(runner.invoke(app, ["scrub", str(tmp_path / "absent.txt")]), 1)
    assert "cannot read" in line


def test_directory_input_without_out_dir_is_usage_error(tmp_path):
    assert "--out-dir" in _one_line_error(runner.invoke(app, ["scrub", str(tmp_path)]), 2)


@pytest.mark.parametrize(
    "host", ["notaurl", "ftp://localhost:11434", "http://localhost:port", "http://"]
)
def test_bad_ollama_host_is_usage_error(note_file, host):
    result = runner.invoke(app, ["scrub", str(note_file), "--llm", "--ollama-host", host])
    assert "--ollama-host" in _one_line_error(result, 2)


def test_ollama_unreachable_is_one_line(note_file, monkeypatch):
    from localscrub.llm import OllamaClient

    def generate(self, prompt, **kwargs):
        raise OllamaError(f"Ollama request to {self.host} failed: connection refused")

    from localscrub.llm import OllamaError

    monkeypatch.setattr(OllamaClient, "generate", generate)
    assert "Ollama" in _one_line_error(runner.invoke(app, ["scrub", str(note_file), "--llm"]), 1)


def test_ner_model_that_cannot_load_is_one_line(note_file, monkeypatch):
    def broken(model, **kwargs):
        raise OSError(f"{model} is not a local folder\nsecond line\nthird line")

    monkeypatch.setattr("localscrub.cli.NerRecognizer", broken)
    result = runner.invoke(app, ["scrub", str(note_file), "--ner", "--ner-model", "made/up"])
    line = _one_line_error(result, 1)
    assert line.startswith("--ner-model made/up: cannot load")


def _recording_ner(monkeypatch, calls):
    from localscrub.recognizers import NerRecognizer

    def fake(model, **kwargs):
        calls.append((model, kwargs))
        return NerRecognizer(pipeline=lambda text: [])

    monkeypatch.setattr("localscrub.cli.NerRecognizer", fake)


@pytest.mark.parametrize("command", ["scrub", "eval"])
def test_ner_revision_and_offline_reach_the_loader(note_file, tmp_path, monkeypatch, command):
    calls = []
    _recording_ner(monkeypatch, calls)
    target = note_file
    if command == "eval":
        target = tmp_path / "corpus.jsonl"
        runner.invoke(app, ["synth", "-n", "1", "--out", str(target)])
    flags = ["--ner", "--ner-model", "acme/ner", "--ner-revision", "a" * 40, "--offline"]
    result = runner.invoke(app, [command, str(target), *flags])
    assert result.exit_code == 0, result.output
    [(model, kwargs)] = calls
    assert model == "acme/ner"
    assert kwargs["revision"] == "a" * 40
    assert kwargs["offline"] is True


def test_ner_defaults_leave_revision_to_the_pin_and_allow_downloads(note_file, monkeypatch):
    calls = []
    _recording_ner(monkeypatch, calls)
    assert runner.invoke(app, ["scrub", str(note_file), "--ner"]).exit_code == 0
    [(model, kwargs)] = calls
    assert model == "obi/deid_roberta_i2b2"
    assert kwargs["revision"] is None  # the loader applies PINNED_REVISIONS
    assert kwargs["offline"] is False


def test_ner_revision_with_a_local_folder_is_usage_error(note_file, tmp_path):
    args = ["scrub", str(note_file), "--ner", "--ner-model", str(tmp_path), "--ner-revision", "x"]
    assert "--ner-revision" in _one_line_error(runner.invoke(app, args), 2)


def test_ner_model_not_cached_offline_is_one_line_without_paths(note_file, monkeypatch):
    from localscrub.recognizers.ner import ModelNotCachedError

    def missing(model, **kwargs):
        raise ModelNotCachedError(f"{model} (revision abc) is not in the local cache")

    monkeypatch.setattr("localscrub.cli.NerRecognizer", missing)
    result = runner.invoke(app, ["scrub", str(note_file), "--ner", "--offline"])
    line = _one_line_error(result, 1)
    assert line == "--ner-model obi/deid_roberta_i2b2: obi/deid_roberta_i2b2 (revision abc) " + (
        "is not in the local cache"
    )
    assert str(note_file.parent) not in result.output


def _ok_llm(monkeypatch):
    from localscrub.llm import OllamaClient

    monkeypatch.setattr(OllamaClient, "generate", lambda self, prompt, **kw: '{"entities": []}')


def test_remote_ollama_host_warns_once(note_file, monkeypatch):
    _ok_llm(monkeypatch)
    host = "http://192.0.2.10:11434"  # RFC 5737 documentation address
    result = runner.invoke(app, ["scrub", str(note_file), "--llm", "--ollama-host", host])
    assert result.exit_code == 0, result.output
    warnings = [line for line in result.stderr.splitlines() if "--ollama-host" in line]
    assert len(warnings) == 1
    assert "192.0.2.10" in warnings[0] and "unencrypted" in warnings[0]
    assert NOTE not in result.stderr


@pytest.mark.parametrize("host", ["http://localhost:11434", "http://127.0.0.1:11434"])
def test_loopback_ollama_host_does_not_warn(note_file, monkeypatch, host):
    _ok_llm(monkeypatch)
    result = runner.invoke(app, ["scrub", str(note_file), "--llm", "--ollama-host", host])
    assert result.exit_code == 0, result.output
    assert "--ollama-host" not in result.stderr


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("not json\n", "line 1 is not JSON"),
        ("[1, 2]\n", "line 1 is not a JSON object"),
        ('\n{"id": "x"}\n', "line 2 lacks field 'entities'"),
        (
            json.dumps(
                {
                    "id": "x",
                    "note_type": "t",
                    "text": MARKER,
                    "entities": [{"type": MARKER, "start": 0, "end": 1, "text": "Z"}],
                }
            )
            + "\n",
            "line 1 has a field of the wrong type or value",
        ),
    ],
)
def test_eval_malformed_corpus_is_one_line(tmp_path, content, reason):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(content, encoding="utf-8")
    line = _one_line_error(runner.invoke(app, ["eval", str(corpus)]), 1)
    assert reason in line
    assert "Quimbleton" not in line


def test_eval_corpus_errors_are_one_line(tmp_path):
    assert "cannot read corpus" in _one_line_error(
        runner.invoke(app, ["eval", str(tmp_path / "absent.jsonl")]), 1
    )
    assert "is a directory" in _one_line_error(runner.invoke(app, ["eval", str(tmp_path)]), 1)
    corpus = tmp_path / "latin.jsonl"
    corpus.write_bytes(b'{"id": "\xe9"}\n')
    assert "not valid UTF-8" in _one_line_error(runner.invoke(app, ["eval", str(corpus)]), 1)


# --- encodings ---


def test_utf8_bom_is_dropped(tmp_path):
    src = tmp_path / "bom.txt"
    src.write_text(NOTE, encoding="utf-8-sig")
    result = runner.invoke(app, ["scrub", str(src), "--json"])
    assert result.exit_code == 0
    plain = runner.invoke(app, ["scrub", "--json"], input=NOTE)
    assert json.loads(result.output)["entities"] == json.loads(plain.output)["entities"]
    text = runner.invoke(app, ["scrub", str(src)]).output
    assert text.startswith("Contact [EMAIL_1]")


def test_encoding_latin1_file_and_stdin(tmp_path):
    raw = "Patient José, contact test@example.com.".encode("latin-1")
    src = tmp_path / "latin.txt"
    src.write_bytes(raw)
    result = runner.invoke(app, ["scrub", str(src), "--encoding", "latin-1"])
    assert result.exit_code == 0
    assert result.output == "Patient José, contact [EMAIL_1]."
    piped = runner.invoke(app, ["scrub", "--encoding", "latin-1"], input=raw)
    assert piped.exit_code == 0
    assert piped.output == "Patient José, contact [EMAIL_1]."


def test_crlf_input_keeps_read_text_newlines(tmp_path):
    src = tmp_path / "crlf.txt"
    src.write_bytes(b"MRN: 4859302\r\nnext line\r\n")
    report = json.loads(runner.invoke(app, ["scrub", str(src), "--json"]).output)
    assert report["stats"]["chars"] == len("MRN: 4859302\nnext line\n")


# --- version ---


def test_version_flag():
    from importlib.metadata import version

    from localscrub import __version__

    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"localscrub {__version__}"
    assert __version__ == version("localscrub")


def test_python_dash_m_version():
    import subprocess
    import sys

    from localscrub import __version__

    proc = subprocess.run(
        [sys.executable, "-m", "localscrub", "--version"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == f"localscrub {__version__}"


# --- batch mode ---


@pytest.fixture
def tree(tmp_path):
    """in/a.txt, in/sub/b.txt, in/skip.md, in/bad.txt (not UTF-8): made-up notes."""
    root = tmp_path / "in"
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text(NOTE, encoding="utf-8")
    (root / "sub" / "b.txt").write_text(NOTE, encoding="utf-8")
    (root / "skip.md").write_text(NOTE, encoding="utf-8")
    (root / "bad.txt").write_bytes(b"MRN: 4859302 \xff")
    return root


def _snapshot(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _no_temp_files(root):
    return not [p for p in root.rglob("*") if p.name.endswith(".tmp")]


def test_batch_recursive_tree(tree, tmp_path):
    out = tmp_path / "out"
    before = _snapshot(tree)
    result = runner.invoke(
        app, ["scrub", str(tree), "--recursive", "--out-dir", str(out), "--reports", "--audits"]
    )
    assert result.exit_code == 1  # bad.txt failed; the others still ran
    assert _snapshot(tree) == before
    assert "[EMAIL_1]" in (out / "a.txt").read_text(encoding="utf-8")
    assert "[MRN_1]" in (out / "sub" / "b.txt").read_text(encoding="utf-8")
    assert not (out / "skip.md").exists()
    assert not (out / "bad.txt").exists() and not (out / "bad.txt.report.json").exists()
    assert _no_temp_files(out)
    assert result.stdout == ""
    assert "2 of 3 files scrubbed, 1 failed; 4 entities, 0 escalations" in result.stderr
    assert "bad.txt" in result.stderr and "--encoding" in result.stderr
    report = json.loads((out / "sub" / "b.txt.report.json").read_text(encoding="utf-8"))
    assert report["source"] == "sub/b.txt"
    audit = (out / "a.txt.audit.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["source"] for line in audit.splitlines()] == [None, None]
    assert "a.txt" not in audit and str(tree) not in audit


def test_batch_audit_appends_across_runs(tree, tmp_path):
    (tree / "bad.txt").unlink()
    out = tmp_path / "out"
    args = ["scrub", str(tree), "--out-dir", str(out), "--audits"]
    assert runner.invoke(app, args).exit_code == 0
    assert runner.invoke(app, args).exit_code == 0
    assert (out / "a.txt.audit.jsonl").read_text(encoding="utf-8").count("\n") == 4


def test_batch_non_recursive_and_glob(tree, tmp_path):
    out = tmp_path / "out"
    result = runner.invoke(app, ["scrub", str(tree), "--out-dir", str(out), "--glob", "*.md"])
    assert result.exit_code == 0
    assert sorted(p.name for p in out.rglob("*")) == ["skip.md"]
    assert "1 of 1 files scrubbed, 0 failed" in result.stderr


def test_batch_explicit_files(tmp_path):
    first, second = tmp_path / "x.txt", tmp_path / "y.log"
    first.write_text(NOTE, encoding="utf-8")
    second.write_text("nothing sensitive", encoding="utf-8")
    out = tmp_path / "out"
    result = runner.invoke(app, ["scrub", str(first), str(second), "--out-dir", str(out)])
    assert result.exit_code == 0
    assert (out / "y.log").read_text(encoding="utf-8") == "nothing sensitive"
    assert "2 of 2 files scrubbed, 0 failed; 2 entities" in result.stderr


def test_batch_missing_file_does_not_stop_the_rest(tmp_path):
    good = tmp_path / "x.txt"
    good.write_text(NOTE, encoding="utf-8")
    out = tmp_path / "out"
    result = runner.invoke(
        app, ["scrub", str(tmp_path / "absent.txt"), str(good), "--out-dir", str(out)]
    )
    assert result.exit_code == 1
    assert (out / "x.txt").exists()
    assert "1 of 2 files scrubbed, 1 failed" in result.stderr


def test_batch_refuses_to_overwrite_inputs(tree):
    before = _snapshot(tree)
    result = runner.invoke(app, ["scrub", str(tree), "--out-dir", str(tree)])
    assert "overwrite" in _one_line_error(result, 2)
    result = runner.invoke(app, ["scrub", str(tree / "a.txt"), "--out-dir", str(tree)])
    assert "overwrite an input" in _one_line_error(result, 2)
    assert _snapshot(tree) == before


def test_batch_out_dir_inside_input_tree_is_not_rescanned(tree):
    (tree / "bad.txt").unlink()
    out = tree / "clean"
    args = ["scrub", str(tree), "-r", "--out-dir", str(out)]
    first = runner.invoke(app, args)
    second = runner.invoke(app, args)
    assert first.exit_code == second.exit_code == 0
    assert "2 of 2 files scrubbed" in second.stderr
    assert not (out / "clean").exists()


def test_batch_same_output_name_is_usage_error(tmp_path):
    for folder in ("one", "two"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "n.txt").write_text(NOTE, encoding="utf-8")
    result = runner.invoke(
        app,
        ["scrub", str(tmp_path / "one"), str(tmp_path / "two"), "--out-dir", str(tmp_path / "o")],
    )
    assert "same output" in _one_line_error(result, 2)


def test_batch_failed_write_leaves_nothing_for_that_file(tree, tmp_path):
    (tree / "bad.txt").unlink()
    out = tmp_path / "out"
    (out / "a.txt.report.json").mkdir(parents=True)  # the rename onto it fails
    result = runner.invoke(app, ["scrub", str(tree), "-r", "--out-dir", str(out), "--reports"])
    assert result.exit_code == 1
    assert not (out / "a.txt").exists()
    assert (out / "sub" / "b.txt").exists()
    assert _no_temp_files(out)
    assert "1 of 2 files scrubbed, 1 failed" in result.stderr


def test_batch_fail_on_detect_report_only(tree):
    (tree / "bad.txt").unlink()
    result = runner.invoke(app, ["scrub", str(tree), "-r", "--report-only", "--fail-on-detect"])
    assert result.exit_code == 3
    assert "2 of 2 files scrubbed" in result.stderr


def test_batch_failure_wins_over_fail_on_detect(tree):
    result = runner.invoke(app, ["scrub", str(tree), "--report-only", "--fail-on-detect"])
    assert result.exit_code == 1


@pytest.mark.parametrize(
    "extra",
    [["--out", "x.txt"], ["--report", "r.json"], ["--audit", "a.jsonl"], ["--json"], ["-"]],
)
def test_batch_single_file_options_are_usage_errors(tree, tmp_path, extra):
    result = runner.invoke(app, ["scrub", str(tree), "--out-dir", str(tmp_path / "o"), *extra])
    _one_line_error(result, 2)


def test_batch_only_flags_need_out_dir(note_file):
    result = runner.invoke(app, ["scrub", str(note_file), "--reports"])
    assert "--out-dir" in _one_line_error(result, 2)


def test_batch_no_matching_files(tmp_path):
    (tmp_path / "in").mkdir()
    result = runner.invoke(app, ["scrub", str(tmp_path / "in"), "--out-dir", str(tmp_path / "o")])
    assert "no input files" in _one_line_error(result, 1)


def test_batch_builds_models_once(tree, tmp_path, monkeypatch):
    import localscrub.cli as cli
    from localscrub.llm import OllamaClient

    (tree / "bad.txt").unlink()
    counts = {"ner": 0, "default": 0, "stage2": 0, "ner_calls": 0}
    real_default = cli.default_recognizers

    class CountingNer:
        name = "ner"

        def __init__(self, model, **kwargs):
            counts["ner"] += 1

        def analyze(self, text):
            counts["ner_calls"] += 1
            return []

    def counting_default():
        counts["default"] += 1
        return real_default()

    class CountingExtractor(cli.LlmExtractor):
        def __init__(self, *args, **kwargs):
            counts["stage2"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(cli, "NerRecognizer", CountingNer)
    monkeypatch.setattr(cli, "default_recognizers", counting_default)
    monkeypatch.setattr(cli, "LlmExtractor", CountingExtractor)
    monkeypatch.setattr(OllamaClient, "generate", lambda self, prompt, **kw: '{"entities": []}')
    result = runner.invoke(
        app, ["scrub", str(tree), "-r", "--out-dir", str(tmp_path / "out"), "--ner", "--llm"]
    )
    assert result.exit_code == 0, result.stderr
    assert counts == {"ner": 1, "default": 1, "stage2": 1, "ner_calls": counts["ner_calls"]}
    assert counts["ner_calls"] >= 2  # the one model ran on both files


def test_synth_wide_formats_is_a_different_deterministic_corpus():
    args = ["synth", "-n", "40", "--seed", "9"]
    default = runner.invoke(app, args)
    wide = runner.invoke(app, [*args, "--wide-formats"])
    again = runner.invoke(app, [*args, "--wide-formats"])
    assert default.exit_code == wide.exit_code == 0
    assert wide.stdout == again.stdout != default.stdout
    types = {json.loads(line)["note_type"] for line in wide.stdout.splitlines()}
    assert types & {"intake_note", "phone_message", "referral_request"}
