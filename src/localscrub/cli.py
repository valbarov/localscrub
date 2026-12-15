"""Command-line interface.

Exit codes (the same for every command):

- 0: success.
- 1: runtime failure: an input or output file cannot be read or written,
  the NER model cannot load, the Ollama backend fails; in batch mode, any
  file failed (the other files are still processed).
- 2: usage error: an invalid option value or combination (Click/Typer use
  the same code for their own parse errors).
- 3: ``scrub --fail-on-detect`` found entities or escalations (for CI gates
  over log samples and fixtures). A failure (1) takes precedence.

Error lines name the option or path and the reason; they never contain
note text or model replies.
"""

from __future__ import annotations

import codecs
import csv
import json
import os
import shutil
import sys
import tempfile
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from localscrub import __version__
from localscrub.analyzer import Analyzer, ScrubResult, apply_stage2
from localscrub.analyzer import scrub as scrub_text
from localscrub.config import ScrubConfig
from localscrub.corpus import SyntheticNote, generate_corpus, write_jsonl
from localscrub.corpus import asqphi as _asqphi
from localscrub.corpus import synthhospital as _synthhospital
from localscrub.corpus.diversify import diversify_corpus
from localscrub.corpus.mtsamples import build_benchmark, fetch
from localscrub.corpus.sft import build_sft_examples
from localscrub.evaluation import evaluate
from localscrub.llm import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    OllamaClient,
    OllamaError,
    is_loopback_host,
)
from localscrub.recognizers import NerBackend, NerRecognizer, Recognizer, default_recognizers
from localscrub.recognizers.ner import DEFAULT_NER_MODEL, OPENMED_NER_MODEL, ModelNotCachedError
from localscrub.report import build_report, write_audit
from localscrub.stage2 import LlmExtractor

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2
EXIT_DETECTED = 3

# Never print local variables in a crash traceback: they hold the note text.
# (typer's default has changed across versions; pin it.)
app = typer.Typer(name="localscrub", no_args_is_help=True, pretty_exceptions_show_locals=False)


class _Failure(Exception):
    """A user-facing error: one line naming the option or path, no note text."""

    def __init__(self, message: str, code: int = EXIT_FAILURE) -> None:
        super().__init__(message)
        self.code = code


def _fail(message: str, code: int = EXIT_FAILURE) -> NoReturn:
    typer.secho(message, err=True, fg=typer.colors.RED)
    raise typer.Exit(code)


def _reason(exc: OSError) -> str:
    """The OS reason without the path repr Python appends to ``str(exc)``."""
    return exc.strerror or type(exc).__name__


def _version(value: bool) -> None:
    if value:
        typer.echo(f"localscrub {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_version, is_eager=True, help="Print the version and exit."
        ),
    ] = False,
) -> None:
    """Local-first PHI/PII de-identification. Your data never leaves your machine."""


def _config(threshold: float) -> ScrubConfig:
    """ScrubConfig for ``--threshold``; exit 2 on a value it rejects."""
    try:
        return ScrubConfig(accept_threshold=threshold)
    except ValueError:
        floor = ScrubConfig().floor_threshold
        _fail(f"--threshold {threshold}: must be between {floor} (the floor) and 1", EXIT_USAGE)


def _check_host(host: str) -> None:
    """Exit 2 unless ``--ollama-host`` is an http(s) URL urllib can open.

    A valid host that is not this machine is allowed (a LAN GPU box), with
    one warning: the prompts carry the note text.
    """
    parts = urllib.parse.urlsplit(host)
    try:
        parts.port  # noqa: B018 - raises ValueError on a bad port
    except ValueError:
        _fail(f"--ollama-host {host}: invalid port", EXIT_USAGE)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        _fail(f"--ollama-host {host}: expected an http:// or https:// URL", EXIT_USAGE)
    if not is_loopback_host(host):
        clear = ", unencrypted (http)" if parts.scheme == "http" else ""
        typer.secho(
            f"warning: --ollama-host {host} is not this machine: the note text in every "
            f"prompt is sent to {parts.hostname} over the network{clear}",
            err=True,
            fg=typer.colors.YELLOW,
        )


def _codec(encoding: str | None) -> str:
    """The codec to decode input with; UTF-8 always drops a leading BOM."""
    if encoding is None:
        return "utf-8-sig"
    try:
        name = codecs.lookup(encoding).name
    except LookupError:
        _fail(f"--encoding {encoding}: unknown encoding", EXIT_USAGE)
    return "utf-8-sig" if name == "utf-8" else encoding


def _decode(data: bytes, codec: str, label: str, encoding: str | None) -> str:
    """Decode input bytes like ``read_text`` does (universal newlines)."""
    try:
        text = data.decode(codec)
    except UnicodeDecodeError as exc:
        # the offset only, never the bytes around it
        hint = "check --encoding" if encoding else "pass --encoding, e.g. --encoding latin-1"
        raise _Failure(
            f"cannot decode {label} as {encoding or 'utf-8'}: invalid data at byte "
            f"{exc.start}; {hint}"
        ) from None
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_path(path: Path, encoding: str | None) -> str:
    """Text of one input file; raises :class:`_Failure` with a one-line reason."""
    if path.is_dir():
        raise _Failure(f"cannot read {path}: is a directory")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise _Failure(f"cannot read {path}: {_reason(exc)}") from None
    return _decode(data, _codec(encoding), str(path), encoding)


def _check_output(option: str, path: Path) -> None:
    """Exit 1 before any work if ``path`` cannot be an output file."""
    if path.is_dir():
        _fail(f"cannot write {option} {path}: is a directory")
    parent = path.parent
    if not parent.is_dir():
        _fail(f"cannot write {option} {path}: folder {parent} does not exist")


def _notice(message: str) -> None:
    typer.secho(message, err=True)


def _recognizers_with_ner(
    backend: NerBackend, model: str, revision: str | None = None, offline: bool = False
) -> tuple[Recognizer, ...]:
    """Default set plus the pretrained NER model; exit 1 if it cannot load.

    The loader prints one notice line before a download or an ONNX export.
    """
    if revision is not None and Path(model).is_dir():
        _fail(
            f"--ner-revision is for a Hugging Face model id; --ner-model {model} is a local folder",
            EXIT_USAGE,
        )
    try:
        ner = NerRecognizer(
            model, backend=backend, revision=revision, offline=offline, notify=_notice
        )
    except ImportError as exc:
        typer.secho(str(exc), err=True, fg=typer.colors.RED)
        raise typer.Exit(1) from exc
    except ModelNotCachedError as exc:  # names model and revision only
        _fail(f"--ner-model {model}: {exc}")
    except ValueError as exc:  # unknown label set
        typer.secho(f"--ner-model {model}: {exc}", err=True, fg=typer.colors.RED)
        raise typer.Exit(1) from exc
    except Exception as exc:  # unknown id, offline, corrupt files: no note text yet
        lines = str(exc).strip().splitlines()
        detail = lines[0][:200] if lines else type(exc).__name__
        _fail(f"--ner-model {model}: cannot load the model: {detail}")
    return (*default_recognizers(), ner)


_NER_BACKEND_HELP = (
    "Inference engine for --ner: torch (default) or onnx — an int8 ONNX export, "
    "~3x faster on CPU with the same model (requires the [ner-onnx] extra)."
)
_NER_MODEL_HELP = (
    "Token-classification model for --ner: a Hugging Face id or a local directory. "
    "Known label sets: i2b2 (the default) and Nemotron-PII "
    f"(e.g. {OPENMED_NER_MODEL}). The default and {OPENMED_NER_MODEL} are pinned to a "
    "Hub commit; any other Hub id without --ner-revision follows the repo's main branch "
    "as it is at first download (later runs reuse that cached copy)."
)
_NER_REVISION_HELP = (
    "Hub revision of --ner-model: a full commit hash pins it (a branch or tag does not). "
    "Overrides the built-in pin; not for a local directory."
)
_OFFLINE_HELP = (
    "Never download a model: an --ner model missing from the local Hugging Face cache "
    "is an error instead (same as HF_HUB_OFFLINE=1). Cached models load without "
    "network access either way."
)


def _read_input(path: Path | None, encoding: str | None = None) -> tuple[str, str]:
    """Return (text, source label) from a file path or stdin."""
    if path is None or str(path) == "-":
        if sys.stdin.isatty():
            typer.secho(
                "no input: pass a file path or pipe text on stdin",
                err=True,
                fg=typer.colors.RED,
            )
            raise typer.Exit(1)
        try:
            if encoding is None:
                return sys.stdin.read(), "<stdin>"  # the console's own encoding
            return _decode(sys.stdin.buffer.read(), _codec(encoding), "stdin", encoding), "<stdin>"
        except UnicodeDecodeError:
            # a text-mode read has no reliable byte offset to report
            _fail(
                f"cannot decode stdin as {sys.stdin.encoding}; pass --encoding, "
                "e.g. --encoding utf-8"
            )
        except _Failure as exc:
            _fail(str(exc), exc.code)
    try:
        return _read_path(path, encoding), str(path)
    except _Failure as exc:
        _fail(str(exc), exc.code)


def _warn_stage2_drops(unmatched: int, invalid: int) -> None:
    """Counts of model items that redacted nothing — numbers only, never text."""
    if unmatched:
        noun = "snippet" if unmatched == 1 else "snippets"
        typer.secho(
            f"stage 2: {unmatched} {noun} not found in the text",
            err=True,
            fg=typer.colors.YELLOW,
        )
    if invalid:
        noun = "item" if invalid == 1 else "items"
        typer.secho(f"stage 2: {invalid} invalid {noun} skipped", err=True, fg=typer.colors.YELLOW)


def _note_stage2_windows(notes: int, windows: int, *, batch: bool) -> None:
    """Say when a long note took more than one stage-2 call (counts only)."""
    if not notes:
        return
    if batch:
        noun = "note" if notes == 1 else "notes"
        message = f"stage 2: {notes} {noun} split into windows ({windows} windows in total)"
    else:
        message = f"stage 2: note split into {windows} windows"
    typer.secho(message, err=True)


@app.command()
def scrub(
    paths: Annotated[
        list[Path] | None,
        typer.Argument(
            help="Input file; omit or use '-' to read stdin. Several files or a folder "
            "run in batch mode (see --out-dir).",
            show_default=False,
        ),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Write redacted text here instead of stdout."),
    ] = None,
    report: Annotated[
        Path | None,
        typer.Option("--report", help="Write the JSON entity report to this file."),
    ] = None,
    json_out: Annotated[
        bool,
        typer.Option("--json", help="Print the JSON report to stdout instead of redacted text."),
    ] = False,
    report_only: Annotated[
        bool,
        typer.Option("--report-only", help="Detect and report without rewriting the text."),
    ] = False,
    audit: Annotated[
        Path | None,
        typer.Option("--audit", help="Append a JSONL audit log (offsets only, no text) here."),
    ] = None,
    threshold: Annotated[
        float,
        typer.Option("--threshold", min=0.0, max=1.0, help="Accept threshold (default 0.8)."),
    ] = 0.8,
    fail_on_detect: Annotated[
        bool,
        typer.Option("--fail-on-detect", help="Exit 3 if anything was detected or escalated."),
    ] = False,
    llm: Annotated[
        bool,
        typer.Option(
            "--llm",
            help="Run stage 2: a local Ollama model extracts context-dependent PHI "
            "(names, places, narrative identifiers) and adjudicates escalations.",
        ),
    ] = False,
    model: Annotated[
        str,
        typer.Option("--model", help="Ollama model for --llm."),
    ] = DEFAULT_MODEL,
    ollama_host: Annotated[
        str,
        typer.Option("--ollama-host", help="Ollama server for --llm."),
    ] = DEFAULT_HOST,
    ner: Annotated[
        bool,
        typer.Option(
            "--ner",
            help="Add the pretrained clinical NER recognizer for names/places "
            "(requires the [ner] extra).",
        ),
    ] = False,
    ner_backend: Annotated[
        NerBackend, typer.Option("--ner-backend", help=_NER_BACKEND_HELP)
    ] = NerBackend.TORCH,
    ner_model: Annotated[str, typer.Option("--ner-model", help=_NER_MODEL_HELP)] = (
        DEFAULT_NER_MODEL
    ),
    ner_revision: Annotated[
        str | None,
        typer.Option("--ner-revision", help=_NER_REVISION_HELP, show_default=False),
    ] = None,
    offline: Annotated[bool, typer.Option("--offline", help=_OFFLINE_HELP)] = False,
    encoding: Annotated[
        str | None,
        typer.Option(
            "--encoding",
            help="Input text encoding, e.g. latin-1 or cp1252. Files default to utf-8 "
            "(a leading BOM is dropped); stdin defaults to the console encoding.",
            show_default=False,
        ),
    ] = None,
    out_dir: Annotated[
        Path | None,
        typer.Option(
            "--out-dir",
            help="Batch mode: write each redacted file here under its relative name. "
            "Models load once for the whole run.",
        ),
    ] = None,
    glob: Annotated[
        str,
        typer.Option("--glob", help="Batch mode: which files to take from a folder input."),
    ] = "*.txt",
    recursive: Annotated[
        bool,
        typer.Option("--recursive", "-r", help="Batch mode: also scan subfolders."),
    ] = False,
    reports: Annotated[
        bool,
        typer.Option("--reports", help="Batch mode: write <name>.report.json next to each output."),
    ] = False,
    audits: Annotated[
        bool,
        typer.Option(
            "--audits",
            help="Batch mode: append <name>.audit.jsonl (offsets only, no text, no file "
            "name) next to each output.",
        ),
    ] = False,
) -> None:
    """Scrub PHI/PII from a text file: redacted text + JSON entity report.

    Batch mode (several inputs, a folder, or --out-dir) writes one output per
    file and a summary line of counts on stderr; it goes on past a failed
    file and exits 1 at the end if any file failed.
    """
    paths = paths or []
    config = _config(threshold)
    if llm:
        _check_host(ollama_host)
    if encoding is not None:
        _codec(encoding)  # exit 2 on an unknown name before any work
    batch = (
        out_dir is not None or len(paths) > 1 or any(str(p) != "-" and p.is_dir() for p in paths)
    )
    if batch:
        _scrub_batch(
            paths,
            out_dir,
            glob=glob,
            recursive=recursive,
            reports=reports,
            audits=audits,
            report_only=report_only,
            fail_on_detect=fail_on_detect,
            encoding=encoding,
            config=config,
            single_file_options={"--out": out, "--report": report, "--audit": audit},
            json_out=json_out,
            build=lambda: _build_pipeline(
                llm,
                model,
                ollama_host,
                ner,
                ner_backend,
                ner_model,
                batch=True,
                ner_revision=ner_revision,
                offline=offline,
            ),
        )
        return
    for flag, given in (("--reports", reports), ("--audits", audits)):
        if given:
            _fail(f"{flag} is for batch mode; add --out-dir", EXIT_USAGE)

    text, source = _read_input(paths[0] if paths else None, encoding)
    for option, target in (("--report", report), ("--audit", audit)):
        if target is not None:
            _check_output(option, target)
    if out is not None and not report_only:
        _check_output("--out", out)
    stage2, recognizers = _build_pipeline(
        llm,
        model,
        ollama_host,
        ner,
        ner_backend,
        ner_model,
        batch=False,
        ner_revision=ner_revision,
        offline=offline,
    )
    try:
        result = scrub_text(text, config, stage2=stage2, recognizers=recognizers)
    except OllamaError as exc:
        typer.secho(str(exc), err=True, fg=typer.colors.RED)
        raise typer.Exit(1) from exc
    if stage2 is not None and stage2.last_stats is not None:
        stats = stage2.last_stats
        if stats.windows > 1:
            _note_stage2_windows(1, stats.windows, batch=False)
        _warn_stage2_drops(stats.unmatched, stats.invalid)
    report_data = build_report(result, source=source)

    option, target = "", Path()
    try:
        if report is not None:
            option, target = "--report", report
            report.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
        if audit is not None:
            option, target = "--audit", audit
            write_audit(result, source, audit)
        if out is not None and not report_only:
            option, target = "--out", out
            out.write_text(result.redacted, encoding="utf-8")
    except OSError as exc:
        _fail(f"cannot write {option} {target}: {_reason(exc)}")

    if json_out or report_only:
        typer.echo(json.dumps(report_data, indent=2))
    elif out is None:
        typer.echo(result.redacted, nl=False)

    if fail_on_detect and (result.entities or result.escalations):
        raise typer.Exit(EXIT_DETECTED)


def _build_pipeline(
    llm: bool,
    model: str,
    ollama_host: str,
    ner: bool,
    ner_backend: NerBackend,
    ner_model: str,
    *,
    batch: bool,
    ner_revision: str | None = None,
    offline: bool = False,
) -> tuple[LlmExtractor | None, tuple[Recognizer, ...] | None]:
    """Stage 2 and the recognizer set, built once per run."""
    stage2 = LlmExtractor(OllamaClient(model=model, host=ollama_host)) if llm else None
    if ner:
        recognizers: tuple[Recognizer, ...] | None = _recognizers_with_ner(
            ner_backend, ner_model, ner_revision, offline
        )
    else:
        # one shared set for the batch; a single file keeps the analyzer default
        recognizers = default_recognizers() if batch else None
    return stage2, recognizers


@dataclass
class _Totals:
    files: int = 0
    done: int = 0
    failed: int = 0
    entities: int = 0
    escalations: int = 0
    unmatched: int = 0
    invalid: int = 0
    split: int = 0  # notes stage 2 read in more than one window
    windows: int = 0  # the windows those notes took


def _batch_inputs(
    paths: list[Path], out_dir: Path | None, glob: str, recursive: bool
) -> list[tuple[Path, Path]]:
    """(input file, relative output name) pairs, in a stable order."""
    out_res = out_dir.resolve() if out_dir is not None else None
    items: list[tuple[Path, Path]] = []
    for path in paths:
        if str(path) == "-":
            _fail("stdin ('-') cannot be mixed with batch inputs", EXIT_USAGE)
        if not path.is_dir():
            items.append((path, Path(path.name)))  # a missing file fails in the loop
            continue
        root = path.resolve()
        if out_res is not None and out_res == root:
            _fail(
                f"--out-dir {out_dir} is the input folder {path}; outputs would overwrite inputs",
                EXIT_USAGE,
            )
        # an output folder inside the input tree is left out of the scan
        skip = out_res if out_res is not None and out_res.is_relative_to(root) else None
        found = path.rglob(glob) if recursive else path.glob(glob)
        for file in sorted(found):
            if not file.is_file():
                continue
            if skip is not None and file.resolve().is_relative_to(skip):
                continue
            items.append((file, file.relative_to(path)))
    return items


def _batch_targets(
    items: list[tuple[Path, Path]],
    out_dir: Path,
    *,
    write_out: bool,
    reports: bool,
    audits: bool,
) -> None:
    """Exit 2 if two files share an output or an output would replace an input."""
    inputs = {src.resolve() for src, _ in items}
    seen: set[Path] = set()
    for _, rel in items:
        targets = [out_dir / rel] if write_out else []
        if reports:
            targets.append(out_dir / f"{rel}.report.json")
        if audits:
            targets.append(out_dir / f"{rel}.audit.jsonl")
        for target in targets:
            resolved = target.resolve()
            if resolved in inputs:
                _fail(f"--out-dir: {target} would overwrite an input file", EXIT_USAGE)
            if resolved in seen:
                _fail(f"--out-dir: two inputs map to the same output {target}", EXIT_USAGE)
            seen.add(resolved)


def _write_all(files: list[tuple[Path, Callable[[Path], None]]]) -> None:
    """Write every file or none: temp names in the target folder, then renames.

    On any error the temp files, and outputs already renamed for this input,
    are removed, so a failed input leaves nothing half-written behind.
    """
    temps: list[tuple[Path, Path]] = []
    renamed: list[Path] = []
    target = Path()
    try:
        for target, fill in files:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(dir=target.parent, prefix=".localscrub-", suffix=".tmp")
            os.close(fd)
            temps.append((Path(name), target))
            fill(Path(name))
        for tmp, target in temps:
            os.replace(tmp, target)
            renamed.append(target)
    except OSError as exc:
        for done in renamed:
            done.unlink(missing_ok=True)
        raise _Failure(f"cannot write {target}: {_reason(exc)}") from None
    finally:
        for tmp, _ in temps:
            tmp.unlink(missing_ok=True)


def _batch_files(
    result: ScrubResult, rel: Path, out_dir: Path, *, write_out: bool, reports: bool, audits: bool
) -> list[tuple[Path, Callable[[Path], None]]]:
    """What to write for one input: (target, function that fills a temp file)."""
    files: list[tuple[Path, Callable[[Path], None]]] = []
    if write_out:
        files.append((out_dir / rel, lambda tmp: tmp.write_text(result.redacted, encoding="utf-8")))
    if reports:
        # the report holds identifier text anyway; its source is the relative name
        data = json.dumps(build_report(result, source=rel.as_posix()), indent=2)
        files.append(
            (out_dir / f"{rel}.report.json", lambda tmp: tmp.write_text(data, encoding="utf-8"))
        )
    if audits:
        audit = out_dir / f"{rel}.audit.jsonl"

        def fill_audit(tmp: Path) -> None:
            if audit.exists():  # append, like --audit, but all-or-nothing
                shutil.copyfile(audit, tmp)
            # source stays null: the audit log holds no text, and a file name can be PHI
            write_audit(result, None, tmp)

        files.append((audit, fill_audit))
    return files


def _scrub_batch(
    paths: list[Path],
    out_dir: Path | None,
    *,
    glob: str,
    recursive: bool,
    reports: bool,
    audits: bool,
    report_only: bool,
    fail_on_detect: bool,
    encoding: str | None,
    config: ScrubConfig,
    single_file_options: dict[str, Path | None],
    json_out: bool,
    build: Callable[[], tuple[LlmExtractor | None, tuple[Recognizer, ...] | None]],
) -> None:
    """Scrub many files with one analyzer; see ``scrub`` for the rules."""
    for option, given in single_file_options.items():
        if given is not None:
            _fail(f"{option} takes one input; in batch mode use --out-dir", EXIT_USAGE)
    if json_out:
        _fail("--json prints one report; in batch mode use --reports", EXIT_USAGE)
    if not paths:
        _fail("--out-dir needs input files or folders, not stdin", EXIT_USAGE)
    write_out = not report_only
    if out_dir is None and (write_out or reports or audits):
        _fail("batch mode needs --out-dir (or --report-only for a check)", EXIT_USAGE)
    items = _batch_inputs(paths, out_dir, glob, recursive)
    if not items:
        _fail(f"no input files (folders are scanned with --glob {glob!r})")
    if out_dir is not None:
        _batch_targets(items, out_dir, write_out=write_out, reports=reports, audits=audits)
        if out_dir.exists() and not out_dir.is_dir():
            _fail(f"--out-dir {out_dir}: not a folder")

    stage2, recognizers = build()
    analyzer = Analyzer(recognizers=recognizers, config=config)
    totals = _Totals(files=len(items))
    for src, rel in items:
        try:
            result = analyzer.analyze(_read_path(src, encoding))
            if stage2 is not None:
                result = apply_stage2(result, stage2, config)
            if out_dir is not None:
                _write_all(
                    _batch_files(
                        result, rel, out_dir, write_out=write_out, reports=reports, audits=audits
                    )
                )
        except _Failure as exc:
            typer.secho(str(exc), err=True, fg=typer.colors.RED)
            totals.failed += 1
            continue
        except OllamaError as exc:  # str() holds no note text (see llm.py)
            typer.secho(f"{src}: {exc}", err=True, fg=typer.colors.RED)
            totals.failed += 1
            continue
        except Exception as exc:  # the message could quote the note: name the type only
            typer.secho(
                f"{src}: failed with an internal error ({type(exc).__name__})",
                err=True,
                fg=typer.colors.RED,
            )
            totals.failed += 1
            continue
        totals.done += 1
        totals.entities += len(result.entities)
        totals.escalations += len(result.escalations)
        if stage2 is not None and stage2.last_stats is not None:
            totals.unmatched += stage2.last_stats.unmatched
            totals.invalid += stage2.last_stats.invalid
            if stage2.last_stats.windows > 1:
                totals.split += 1
                totals.windows += stage2.last_stats.windows

    _note_stage2_windows(totals.split, totals.windows, batch=True)
    _warn_stage2_drops(totals.unmatched, totals.invalid)
    typer.secho(
        f"{totals.done} of {totals.files} files scrubbed, {totals.failed} failed; "
        f"{totals.entities} entities, {totals.escalations} escalations",
        err=True,
    )
    if totals.failed:
        raise typer.Exit(EXIT_FAILURE)
    if fail_on_detect and (totals.entities or totals.escalations):
        raise typer.Exit(EXIT_DETECTED)


@app.command()
def synth(
    count: Annotated[
        int,
        typer.Option("--count", "-n", min=1, help="Number of notes to generate."),
    ] = 100,
    seed: Annotated[
        int,
        typer.Option("--seed", help="RNG seed; the same seed always yields the same corpus."),
    ] = 0,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Write JSONL here instead of stdout."),
    ] = None,
    note_type: Annotated[
        list[str] | None,
        typer.Option("--note-type", help="Restrict to these note types (repeatable)."),
    ] = None,
    wide_formats: Annotated[
        bool,
        typer.Option(
            "--wide-formats",
            help="Write dates, record numbers and plan IDs in a wider set of formats and "
            "labels, and add three note types. A different corpus: without the flag the "
            "output for a seed does not change.",
        ),
    ] = False,
    diversify: Annotated[
        bool,
        typer.Option(
            "--diversify",
            help="Paraphrase prose with a local Ollama model (needs a running GPU model); "
            "gold spans stay exact, rejected rewrites fall back to template prose.",
        ),
    ] = False,
    model: Annotated[
        str,
        typer.Option("--model", help="Ollama model for --diversify."),
    ] = DEFAULT_MODEL,
    ollama_host: Annotated[
        str,
        typer.Option("--ollama-host", help="Ollama server for --diversify."),
    ] = DEFAULT_HOST,
) -> None:
    """Generate a synthetic clinical-note corpus with gold PHI spans (JSONL).

    Every identifier is fabricated from reserved/fictional ranges — no real
    PHI is involved at any point. One JSON object per line: id, note_type,
    text, and the exact gold entities (type, start, end, text).
    """
    if diversify:
        _check_host(ollama_host)
    try:
        notes = generate_corpus(count, seed=seed, note_types=note_type, wide_formats=wide_formats)
    except ValueError as exc:
        typer.secho(str(exc), err=True, fg=typer.colors.RED)
        raise typer.Exit(2) from exc

    if diversify:

        def _progress(done: int, total: int) -> None:
            typer.secho(f"diversify {done}/{total}", err=True)

        try:
            notes, fallbacks = diversify_corpus(
                notes, model=model, host=ollama_host, seed=seed, on_progress=_progress
            )
        except OllamaError as exc:
            typer.secho(str(exc), err=True, fg=typer.colors.RED)
            raise typer.Exit(1) from exc
        if fallbacks:
            typer.secho(
                f"{fallbacks}/{len(notes)} rewrites rejected; those notes keep template prose",
                err=True,
                fg=typer.colors.YELLOW,
            )

    if out is not None:
        try:
            write_jsonl(notes, out)
        except OSError as exc:
            typer.secho(f"cannot write {out}: {exc}", err=True, fg=typer.colors.RED)
            raise typer.Exit(1) from exc
    else:
        # ensure_ascii guards against non-UTF-8 console encodings on Windows;
        # --out writes real UTF-8 instead.
        for note in notes:
            typer.echo(json.dumps(note.to_dict(), ensure_ascii=True))


@app.command()
def mtsamples(
    csv_path: Annotated[
        Path,
        typer.Option("--csv", help="Path to the MTSamples CSV."),
    ] = Path("data/mtsamples/mtsamples.csv"),
    count: Annotated[
        int,
        typer.Option("--count", "-n", min=1, help="Number of benchmark notes."),
    ] = 100,
    seed: Annotated[
        int,
        typer.Option("--seed", help="RNG seed; same CSV + seed, same benchmark."),
    ] = 0,
    injections: Annotated[
        int,
        typer.Option("--injections", min=0, help="Narrative PHI injections per note."),
    ] = 4,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Write JSONL here instead of stdout."),
    ] = None,
    do_fetch: Annotated[
        bool,
        typer.Option("--fetch", help="Download the public CSV first if it is missing."),
    ] = False,
) -> None:
    """Build the MTSamples-injection benchmark (JSONL with exact gold spans).

    Synthetic identifiers are injected into authentic public
    medical-transcription prose at known offsets — narrative sentences, no
    labels. Score it with `localscrub eval`.
    """
    try:
        if do_fetch:
            fetch(csv_path)
        elif not csv_path.exists():
            typer.secho(
                f"{csv_path} not found; pass --fetch to download the public MTSamples CSV",
                err=True,
                fg=typer.colors.RED,
            )
            raise typer.Exit(1)
        notes = build_benchmark(csv_path, count, seed=seed, injections=injections)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        typer.secho(str(exc), err=True, fg=typer.colors.RED)
        raise typer.Exit(1) from exc

    if out is not None:
        try:
            write_jsonl(notes, out)
        except OSError as exc:
            typer.secho(f"cannot write {out}: {exc}", err=True, fg=typer.colors.RED)
            raise typer.Exit(1) from exc
    else:
        for note in notes:
            typer.echo(json.dumps(note.to_dict(), ensure_ascii=True))


@app.command()
def synthhospital(
    jsonl_path: Annotated[
        Path,
        typer.Option("--jsonl", help="Path to the Synthetic Hospital patient_profiles.jsonl."),
    ] = _synthhospital.DEFAULT_PATH,
    count: Annotated[
        int,
        typer.Option("--count", "-n", min=1, help="Number of benchmark notes."),
    ] = 100,
    seed: Annotated[
        int,
        typer.Option("--seed", help="RNG seed; same JSONL + seed, same benchmark."),
    ] = 0,
    injections: Annotated[
        int,
        typer.Option("--injections", min=0, help="Narrative PHI injections per note."),
    ] = 4,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Write JSONL here instead of stdout."),
    ] = None,
    do_fetch: Annotated[
        bool,
        typer.Option("--fetch", help="Download the public JSONL first if it is missing."),
    ] = False,
) -> None:
    """Build the Synthetic Hospital injection benchmark (experimental).

    Synthetic identifiers are injected into the EHR-style encounter notes of
    the public Synthetic Hospital corpus (arXiv:2609.30027, fully synthetic)
    at known offsets; the header date and provider name of each note are
    gold as well. Score it with `localscrub eval`.
    """
    try:
        if do_fetch:
            _synthhospital.fetch(jsonl_path)
        elif not jsonl_path.exists():
            typer.secho(
                f"{jsonl_path} not found; pass --fetch to download the public JSONL",
                err=True,
                fg=typer.colors.RED,
            )
            raise typer.Exit(1)
        notes = _synthhospital.build_benchmark(jsonl_path, count, seed=seed, injections=injections)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        typer.secho(str(exc), err=True, fg=typer.colors.RED)
        raise typer.Exit(1) from exc

    if out is not None:
        try:
            write_jsonl(notes, out)
        except OSError as exc:
            typer.secho(f"cannot write {out}: {exc}", err=True, fg=typer.colors.RED)
            raise typer.Exit(1) from exc
    else:
        for note in notes:
            typer.echo(json.dumps(note.to_dict(), ensure_ascii=True))


@app.command()
def asqphi(
    path: Annotated[
        Path,
        typer.Option("--path", help="Path to ASQ-PHI's synthetic_clinical_queries.txt."),
    ] = _asqphi.DEFAULT_PATH,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Write JSONL here instead of stdout."),
    ] = None,
    do_fetch: Annotated[
        bool,
        typer.Option("--fetch", help="Download the public dataset file first if it is missing."),
    ] = False,
) -> None:
    """Convert the ASQ-PHI query benchmark to corpus JSONL (experimental).

    ASQ-PHI (doi:10.1016/j.dib.2026.112586, MIT license, fully synthetic) is
    1,051 short clinical search queries: 832 with labeled identifiers and
    219 hard negatives with none (note type `asqphi-negative`). Nothing is
    injected; the gold spans are the dataset's own labels. Score it with
    `localscrub eval`.
    """
    try:
        if do_fetch:
            _asqphi.fetch(path)
        elif not path.exists():
            typer.secho(
                f"{path} not found; pass --fetch to download the public dataset file",
                err=True,
                fg=typer.colors.RED,
            )
            raise typer.Exit(1)
        notes = _asqphi.build_benchmark(path)
    except (OSError, ValueError) as exc:
        typer.secho(str(exc), err=True, fg=typer.colors.RED)
        raise typer.Exit(1) from exc

    if out is not None:
        try:
            write_jsonl(notes, out)
        except OSError as exc:
            typer.secho(f"cannot write {out}: {exc}", err=True, fg=typer.colors.RED)
            raise typer.Exit(1) from exc
    else:
        for note in notes:
            typer.echo(json.dumps(note.to_dict(), ensure_ascii=True))


@app.command()
def sft(
    count: Annotated[
        int,
        typer.Option("--count", "-n", min=1, help="Number of training examples."),
    ] = 2000,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Corpus seed; keep disjoint from eval seeds."),
    ] = 7,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Write JSONL here instead of stdout."),
    ] = None,
) -> None:
    """Build the stage-2 SFT dataset for the LoRA fine-tune recipe.

    One example per synthetic note: the exact stage-2 extraction prompt
    (stage-1 escalation hints included) paired with the gold answer in the
    extractor's reply format. See docs/finetune.md.
    """
    examples = build_sft_examples(generate_corpus(count, seed=seed))
    if out is not None:
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", encoding="utf-8", newline="\n") as fh:
                for example in examples:
                    fh.write(json.dumps(example, ensure_ascii=False))
                    fh.write("\n")
        except OSError as exc:
            typer.secho(f"cannot write {out}: {exc}", err=True, fg=typer.colors.RED)
            raise typer.Exit(1) from exc
    else:
        for example in examples:
            typer.echo(json.dumps(example, ensure_ascii=True))


def _read_corpus(path: Path) -> list[SyntheticNote]:
    """Gold JSONL corpus, or a :class:`_Failure` naming the line and what is wrong.

    The reasons name JSON positions and field names only, never values: a
    malformed corpus may hold note text in any field.
    """
    label = f"cannot read corpus {path}"
    if path.is_dir():
        raise _Failure(f"{label}: is a directory")
    notes: list[SyntheticNote] = []
    lineno = 0
    try:
        with path.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):  # noqa: B007 - read after the loop
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise _Failure(f"{label}: line {lineno} is not JSON ({exc.msg})") from None
                if not isinstance(data, dict):
                    raise _Failure(f"{label}: line {lineno} is not a JSON object")
                try:
                    notes.append(SyntheticNote.from_dict(data))
                except KeyError as exc:  # the key is a schema name, not a value
                    raise _Failure(f"{label}: line {lineno} lacks field {exc.args[0]!r}") from None
                except (TypeError, ValueError, AssertionError, AttributeError):
                    raise _Failure(
                        f"{label}: line {lineno} has a field of the wrong type or value"
                    ) from None
    except OSError as exc:
        raise _Failure(f"{label}: {_reason(exc)}") from None
    except UnicodeDecodeError:
        raise _Failure(f"{label}: line {lineno + 1} is not valid UTF-8") from None
    return notes


@app.command("eval")
def eval_corpus(
    corpus: Annotated[
        Path,
        typer.Argument(help="Gold-labeled JSONL corpus (as written by `localscrub synth`)."),
    ],
    json_out: Annotated[
        bool,
        typer.Option("--json", help="Print the full JSON report instead of the table."),
    ] = False,
    threshold: Annotated[
        float,
        typer.Option("--threshold", min=0.0, max=1.0, help="Accept threshold (default 0.8)."),
    ] = 0.8,
    llm: Annotated[
        bool,
        typer.Option("--llm", help="Score the full cascade: stage 1 + stage-2 Ollama pass."),
    ] = False,
    model: Annotated[
        str,
        typer.Option("--model", help="Ollama model for --llm."),
    ] = DEFAULT_MODEL,
    ollama_host: Annotated[
        str,
        typer.Option("--ollama-host", help="Ollama server for --llm."),
    ] = DEFAULT_HOST,
    ner: Annotated[
        bool,
        typer.Option(
            "--ner",
            help="Add the pretrained clinical NER recognizer (requires the [ner] extra).",
        ),
    ] = False,
    ner_backend: Annotated[
        NerBackend, typer.Option("--ner-backend", help=_NER_BACKEND_HELP)
    ] = NerBackend.TORCH,
    ner_model: Annotated[str, typer.Option("--ner-model", help=_NER_MODEL_HELP)] = (
        DEFAULT_NER_MODEL
    ),
    ner_revision: Annotated[
        str | None,
        typer.Option("--ner-revision", help=_NER_REVISION_HELP, show_default=False),
    ] = None,
    offline: Annotated[bool, typer.Option("--offline", help=_OFFLINE_HELP)] = False,
) -> None:
    """Score the analyzer against a gold corpus: per-entity precision/recall.

    Prints a markdown results table (relaxed = type + overlap, strict =
    type + exact boundaries) plus redaction recall — the fraction of gold
    spans fully removed from the output, escalations included.
    """
    config = _config(threshold)
    if llm:
        _check_host(ollama_host)
    try:
        notes = _read_corpus(corpus)
    except _Failure as exc:
        _fail(str(exc), exc.code)
    if not notes:
        typer.secho(f"corpus {corpus} is empty", err=True, fg=typer.colors.RED)
        raise typer.Exit(1)

    stage2 = LlmExtractor(OllamaClient(model=model, host=ollama_host)) if llm else None
    recognizers = (
        _recognizers_with_ner(ner_backend, ner_model, ner_revision, offline) if ner else None
    )
    try:
        report = evaluate(
            notes,
            config=config,
            stage2=stage2,
            recognizers=recognizers,
        )
    except OllamaError as exc:
        typer.secho(str(exc), err=True, fg=typer.colors.RED)
        raise typer.Exit(1) from exc
    if json_out:
        typer.echo(json.dumps(report.to_dict(), indent=2))
    else:
        typer.echo(report.format_table())
        typer.echo(
            f"\n{report.notes} notes, {report.total_gold} gold spans; "
            f"redaction recall {report.redaction_recall:.3f}"
        )
