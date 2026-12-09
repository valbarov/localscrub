r"""Per-span benchmark runner: one system over one gold corpus, outcome per gold span.

`localscrub eval` reports aggregate counts only. This runner scores the same
notes with the same rules (``localscrub.evaluation``) but writes one record
per gold span and one per note, so ``scripts/bench_ci.py`` can bootstrap
confidence intervals with the note as the resampling unit and pair systems
on the same notes.

    # corpora for the 2026-12-07 rerun (template + MTSamples seeds 1-5, MedDeID test)
    uv run python scripts/bench_spans.py prepare --out data/benchmarks/2026-12-07-stats

    # one system over one corpus
    uv run --extra ner --group bench python scripts/bench_spans.py run \
        --corpus data/benchmarks/2026-12-07-stats/corpora/template-s1.jsonl \
        --system ner --out data/benchmarks/2026-12-07-stats/runs

Systems, each at localscrub 0.4.0 defaults (the configuration `localscrub
eval` runs with the matching flags):

- ``stage1``   rules only                    (`localscrub eval`)
- ``ner``      stage 1 + NER on CPU          (`localscrub eval --ner`)
- ``llm``      stage 1 + stage-2 LLM         (`localscrub eval --llm`)
- ``ner-llm``  stage 1 + NER + stage-2 LLM   (`localscrub eval --ner --llm`)
- ``presidio`` Presidio baseline, with the type map and threshold of
  ``scripts/bench_presidio.py`` (needs ``--group bench``)
- ``ner-openmed``    stage 1 + NER on CPU with the OpenMed 44M checkpoint
  (`localscrub eval --ner --ner-model OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1`),
  pinned to ``OPENMED_NER_REVISION``
- ``openmed-native`` the same checkpoint through OpenMed's own
  ``deidentify()`` with its default post-processing, as an outside user runs
  it (see ``OpenMedNativeSystem``). Needs the released package in an overlay,
  never in the project environment::

      uv run --extra ner --with "openmed[hf]==4.0.0" python scripts/bench_spans.py run \
          --corpus ... --system openmed-native --out ...

Outputs per run, next to each other in ``<out>/<system>/``:

- ``<corpus>.spans.jsonl``: one line per gold span: corpus, seed, note id,
  span index, type, offsets, redacted, relaxed_hit, strict_hit, and (runs
  made after the OpenMed systems were added) ``redacted_alnum``: every
  letter and digit removed, a sensitivity rule (see ``alnum_covered``);
- ``<corpus>.notes.jsonl``: one line per note: false positives (relaxed and
  strict, total and per type), timing, stage-2 counters, and in the newer
  runs ``n_removed_outside_gold`` (removed intervals that overlap no gold
  span) and ``fp_relaxed_on_gold`` (relaxed false positives that overlap a
  gold span of their own type: the second fragment of a split name, a
  duplicate);
- ``<corpus>.meta.json``: versions, configuration, machine, timing, the
  aggregate report. Written last: its presence marks a finished run.

Every run re-aggregates its own span and note records and checks them
against ``localscrub.evaluation.score`` on the same predictions (the function
``localscrub eval`` reports); a mismatch aborts the run.

No output, log line or error message holds note text: ids, offsets, types,
booleans and counts only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
import urllib.request
import warnings
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from localscrub import __version__
from localscrub.corpus import SyntheticNote
from localscrub.entities import EntityType
from localscrub.evaluation import EvalReport, NotePrediction, _covered, score

REPO = Path(__file__).resolve().parents[1]
SYSTEMS = ("stage1", "ner", "presidio", "llm", "ner-llm", "ner-openmed", "openmed-native")
LLM_SYSTEMS = ("llm", "ner-llm")
NER_SYSTEMS = ("ner", "ner-llm", "ner-openmed")
#: NER systems whose checkpoint is fixed, whatever --ner-model says
NER_MODEL_OF = {"ner-openmed": "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"}

#: OpenMed ``deidentify()`` label (the raw ``PIIEntity.label``: the model's
#: Nemotron-PII labels plus the names of OpenMed's regex patterns and
#: recognizers, as seen in the 2026-12-07 runs) ->
#: localscrub EntityType, in the manner of ``bench_presidio.PRESIDIO_TO_LOCALSCRUB``.
#: Name and address parts follow localscrub's own ``OPENMED_LABEL_MAP`` (the
#: NER tier's map for this checkpoint); the structured types map to their
#: Safe Harbor letter. Every masked span is removed text and counts toward
#: redaction recall whatever its label; labels not listed here (age, gender,
#: race_ethnicity, occupation, language, country, time, blood_type,
#: user_name, swift_bic / bic, iban, bank_routing_number, pin, cvv, ...)
#: have no gold equivalent and are excluded from the typed metrics, so they
#: neither help nor hurt typed precision (their counts are kept per note as
#: ``openmed_unmapped``). Same choices as for Presidio: an IBAN or routing
#: number is not mapped to ACCOUNT_NUMBER, and a bare ``time`` is not a date.
OPENMED_TO_LOCALSCRUB: dict[str, EntityType] = {
    "first_name": EntityType.NAME,
    "last_name": EntityType.NAME,
    "company_name": EntityType.NAME,  # employer / facility: Safe Harbor (A)
    "ORGANIZATION": EntityType.NAME,  # OpenMed's organization recognizer, same reason
    "street_address": EntityType.GEO_SUBDIVISION,
    "city": EntityType.GEO_SUBDIVISION,
    "county": EntityType.GEO_SUBDIVISION,
    "state": EntityType.GEO_SUBDIVISION,  # as in OPENMED_LABEL_MAP
    "postcode": EntityType.GEO_SUBDIVISION,
    "coordinate": EntityType.GEO_SUBDIVISION,  # geocode, (B)
    "date": EntityType.DATE,
    "date_of_birth": EntityType.DATE,
    "date_time": EntityType.DATE,
    "phone_number": EntityType.PHONE,
    "fax_number": EntityType.FAX,
    "email": EntityType.EMAIL,
    "ssn": EntityType.SSN,
    "medical_record_number": EntityType.MRN,
    "mrn": EntityType.MRN,
    "health_plan_beneficiary_number": EntityType.HEALTH_PLAN_ID,
    "account_number": EntityType.ACCOUNT_NUMBER,
    "certificate_license_number": EntityType.LICENSE_NUMBER,
    "npi": EntityType.LICENSE_NUMBER,  # as localscrub's LicenseNumberRecognizer
    "vehicle_identifier": EntityType.VEHICLE_ID,
    "license_plate": EntityType.VEHICLE_ID,
    "device_identifier": EntityType.DEVICE_ID,
    "mac_address": EntityType.DEVICE_ID,
    "url": EntityType.URL,
    "ipv4": EntityType.IP_ADDRESS,
    "ipv6": EntityType.IP_ADDRESS,
    "biometric_identifier": EntityType.BIOMETRIC_ID,
    "unique_id": EntityType.OTHER_UNIQUE_ID,
    "employee_id": EntityType.OTHER_UNIQUE_ID,
    "customer_id": EntityType.OTHER_UNIQUE_ID,
    "credit_debit_card": EntityType.CREDIT_CARD,
    "credit_card": EntityType.CREDIT_CARD,
    "debit_card": EntityType.CREDIT_CARD,
    "tax_id": EntityType.NATIONAL_ID,  # as Presidio's US_ITIN
    "national_id": EntityType.NATIONAL_ID,
    "api_key": EntityType.SECRET,
    "password": EntityType.SECRET,
}

#: seeds of the generated corpora. Not 0 (the CLI default, used ad hoc while
#: developing), 7 (the SFT training corpus) or 42 (the evaluation seed every
#: earlier result was measured and tuned on).
EVAL_SEEDS = (1, 2, 3, 4, 5)
NOTES_PER_SEED = 500
MTSAMPLES_INJECTIONS = 4  # the CLI default and the earlier benchmark's value
MEDDEID_SOURCE = REPO / "data/benchmarks/meddeid-benchmark/test.jsonl"
MEDDEID_SOURCE_SHA256 = "c6089f2e36cbca90571941ce3a7f29954aea14e1c6487cb950c157999589be7e"
MTSAMPLES_CSV = REPO / "data/mtsamples/mtsamples.csv"


# --------------------------------------------------------------------------- helpers


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _powershell(command: str) -> str | None:
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def machine_info() -> dict[str, object]:
    """CPU, GPU and power facts for the timing columns; never fails."""
    info: dict[str, object] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": _powershell("(Get-CimInstance Win32_Processor | Select-Object -First 1).Name")
        or platform.processor(),
        "logical_cpus": os.cpu_count(),
    }
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        info["nvidia_smi"] = out.stdout.strip() if out.returncode == 0 else None
        if out.returncode != 0:
            info["nvidia_smi_error"] = (out.stdout + out.stderr).strip()[:200]
    except (OSError, subprocess.SubprocessError) as exc:
        info["nvidia_smi"] = None
        info["nvidia_smi_error"] = type(exc).__name__
    gpus = _powershell(
        "Get-CimInstance Win32_VideoController | "
        "ForEach-Object { $_.Name + ' | ' + $_.Status + ' | ' + $_.ConfigManagerErrorCode }"
    )
    info["display_adapters"] = gpus.splitlines() if gpus else None
    # BatteryStatus 2 = on AC power (Win32_Battery); None on a desktop
    battery = _powershell("(Get-CimInstance Win32_Battery | Select-Object -First 1).BatteryStatus")
    info["battery_status"] = battery
    info["on_ac_power"] = None if battery is None else battery.strip() == "2"
    return info


def ollama_info(host: str, model: str) -> dict[str, object]:
    """Ollama version, the model's digest, and how much of it sits on the GPU."""

    def get(path: str) -> dict:
        with urllib.request.urlopen(host.rstrip("/") + path, timeout=10) as resp:
            return json.loads(resp.read().decode())

    info: dict[str, object] = {"host": host, "model": model}
    try:
        info["version"] = get("/api/version").get("version")
        tags = get("/api/tags").get("models", [])
        row = next((m for m in tags if m.get("name") == model or m.get("model") == model), None)
        info["digest"] = row.get("digest") if row else None
        info["details"] = row.get("details") if row else None
        ps = get("/api/ps").get("models", [])
        loaded = next((m for m in ps if m.get("name") == model or m.get("model") == model), None)
        if loaded:
            size, vram = loaded.get("size") or 0, loaded.get("size_vram") or 0
            info["loaded_size"] = size
            info["loaded_size_vram"] = vram
            info["gpu_share"] = round(vram / size, 4) if size else None
            info["context_length"] = loaded.get("context_length")
    except OSError as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return info


def read_corpus(path: Path) -> list[SyntheticNote]:
    # the CLI's reader: the same validation and error messages (no note text)
    from localscrub.cli import _Failure, _read_corpus

    try:
        return _read_corpus(path)
    except _Failure as exc:
        raise SystemExit(str(exc)) from None


def corpus_identity(path: Path) -> tuple[str, int | None]:
    """(corpus kind, seed) from a prepared file name: template-s3 -> (template, 3)."""
    stem = path.name.removesuffix(".jsonl")
    kind, sep, seed = stem.rpartition("-s")
    if sep and seed.isdigit():
        return kind, int(seed)
    return stem, None


# --------------------------------------------------------------------------- scoring


def match_note(note: SyntheticNote, pred: NotePrediction) -> dict[str, object]:
    """Per-span outcomes for one note, by the exact rules of ``evaluation.score``.

    Matching is greedy in prediction order and one-to-one, exactly as in
    ``score``: each prediction takes the first unmatched gold span of its type
    that it overlaps (relaxed) or equals (strict).
    """
    hits: dict[bool, set[int]] = {}
    fps: dict[bool, Counter[EntityType]] = {}
    on_gold = 0  # relaxed FPs overlapping a gold span of their type (fragments, duplicates)
    for strict in (True, False):
        matched: set[int] = set()
        fp: Counter[EntityType] = Counter()
        for etype, start, end in pred.spans:
            hit = None
            for i, span in enumerate(note.spans):
                if i in matched or span.type is not etype:
                    continue
                if strict:
                    if (start, end) == (span.start, span.end):
                        hit = i
                        break
                elif start < span.end and end > span.start:
                    hit = i
                    break
            if hit is None:
                fp[etype] += 1
                if not strict and any(
                    span.type is etype and start < span.end and end > span.start
                    for span in note.spans
                ):
                    on_gold += 1
            else:
                matched.add(hit)
        hits[strict] = matched
        fps[strict] = fp
    removed = list(pred.removed)
    redacted = [_covered(span, removed) for span in note.spans]
    redacted_alnum = [
        ok or alnum_covered(note.text, span.start, span.end, removed)
        for ok, span in zip(redacted, note.spans, strict=True)
    ]
    outside = sum(
        1 for start, end in removed if not any(start < s.end and end > s.start for s in note.spans)
    )
    return {
        "strict": hits[True],
        "relaxed": hits[False],
        "fp": fps,
        "redacted": redacted,
        "redacted_alnum": redacted_alnum,
        "removed_outside_gold": outside,
        "fp_relaxed_on_gold": on_gold,
    }


def alnum_covered(text: str, start: int, end: int, removed: Sequence[tuple[int, int]]) -> bool:
    """True if every letter and digit of ``text[start:end]`` lies in a removed interval.

    A sensitivity rule next to ``evaluation``'s every-character rule: a span
    masked in fragments ("[FIRST_NAME] [LAST_NAME]") leaves only the space or
    punctuation between the fragments, which identifies no one.
    """
    for i in range(start, end):
        if text[i].isalnum() and not any(s <= i < e for s, e in removed):
            return False
    return True


def aggregate(span_rows: Sequence[dict], note_rows: Sequence[dict]) -> dict[str, object]:
    """``EvalReport.to_dict()``-shaped aggregate rebuilt from the per-span/per-note records."""
    gold: Counter[str] = Counter()
    red: Counter[str] = Counter()
    tp = {"relaxed": Counter(), "strict": Counter()}
    fp = {"relaxed": Counter(), "strict": Counter()}
    for row in span_rows:
        gold[row["type"]] += 1
        red[row["type"]] += row["redacted"]
        tp["relaxed"][row["type"]] += row["relaxed_hit"]
        tp["strict"][row["type"]] += row["strict_hit"]
    for row in note_rows:
        for mode in ("relaxed", "strict"):
            fp[mode].update(row[f"fp_{mode}_by_type"])

    def metrics(t: int, f: int, n: int) -> dict[str, float | int]:
        p = t / (t + f) if t + f else 0.0
        r = t / (t + n) if t + n else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return {
            "tp": t,
            "fp": f,
            "fn": n,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        }

    present = set(gold) | set(fp["relaxed"]) | set(fp["strict"])
    types = [t.value for t in EntityType if t.value in present]
    total = sum(gold.values())
    out: dict[str, object] = {
        "notes": len(note_rows),
        "gold": total,
        "redaction_recall": round(sum(red.values()) / total, 4) if total else 0.0,
    }
    for mode in ("relaxed", "strict"):
        t = sum(tp[mode].values())
        f = sum(fp[mode].values())
        out[f"{mode}_overall"] = metrics(t, f, total - t)
    out["types"] = {
        t: {
            "gold": gold[t],
            "redacted": red[t],
            "relaxed": metrics(tp["relaxed"][t], fp["relaxed"][t], gold[t] - tp["relaxed"][t]),
            "strict": metrics(tp["strict"][t], fp["strict"][t], gold[t] - tp["strict"][t]),
        }
        for t in types
    }
    return out


def check_against_score(report: EvalReport, rebuilt: dict[str, object]) -> None:
    expected = report.to_dict()
    expected.pop("llm_failures", None)
    if expected != rebuilt:
        diff = sorted(k for k in expected if expected.get(k) != rebuilt.get(k))
        raise SystemExit(f"per-span aggregate differs from evaluation.score in: {diff}")


# --------------------------------------------------------------------------- systems


class CascadeSystem:
    """``evaluation.evaluate``'s loop, one note at a time, with timing."""

    def __init__(self, system: str, args: argparse.Namespace) -> None:
        from localscrub.analyzer import Analyzer
        from localscrub.config import ScrubConfig

        self.config = ScrubConfig(accept_threshold=args.threshold)
        self.meta: dict[str, object] = {"threshold": args.threshold}
        recognizers = None
        if system in NER_SYSTEMS:
            from localscrub.cli import _recognizers_with_ner
            from localscrub.recognizers import NerBackend
            from localscrub.recognizers.ner import resolve_revision

            model = NER_MODEL_OF.get(system, args.ner_model)
            if system in NER_MODEL_OF and args.ner_revision is None:
                # pinned in localscrub 0.4.0 (PINNED_REVISIONS); fail if that changes
                from localscrub.recognizers.ner import PINNED_REVISIONS

                if model not in PINNED_REVISIONS:
                    raise SystemExit(f"{model} is no longer pinned by localscrub")
            t0 = time.perf_counter()
            recognizers = _recognizers_with_ner(
                NerBackend(args.ner_backend), model, args.ner_revision, args.offline
            )
            self.meta["ner"] = {
                "model": model,
                "revision": resolve_revision(model, args.ner_revision),
                "backend": args.ner_backend,
                "load_seconds": round(time.perf_counter() - t0, 2),
            }
            try:
                import torch
                import transformers

                self.meta["ner"]["torch"] = torch.__version__
                self.meta["ner"]["transformers"] = transformers.__version__
                self.meta["ner"]["torch_threads"] = torch.get_num_threads()
                self.meta["ner"]["cuda_available"] = torch.cuda.is_available()
            except ImportError:
                pass
        self.analyzer = Analyzer(recognizers=recognizers, config=self.config)
        self.stage2 = None
        if system in LLM_SYSTEMS:
            from localscrub.llm import OllamaClient
            from localscrub.stage2 import LlmExtractor

            self.stage2 = LlmExtractor(OllamaClient(model=args.model, host=args.ollama_host))
            self.meta["stage2"] = {
                "model": args.model,
                "host": args.ollama_host,
                "seed": self.stage2.seed,
                "temperature": 0.0,
                "num_ctx": self.stage2.num_ctx,
                "num_predict": self.stage2.num_predict,
                "client_timeout_s": self.stage2.client.timeout,
            }
            # Load the model before timing, with the run's num_ctx (a different
            # num_ctx would reload it on the first note).
            t0 = time.perf_counter()
            self.stage2.client.generate(
                "Reply with OK.",
                seed=self.stage2.seed,
                temperature=0.0,
                num_ctx=self.stage2.num_ctx,
                num_predict=4,
            )
            self.meta["stage2"]["warmup_seconds"] = round(time.perf_counter() - t0, 2)
            self.meta["stage2"]["ollama"] = ollama_info(args.ollama_host, args.model)

    def predict(self, index: int, text: str) -> tuple[NotePrediction, dict[str, object]]:
        from localscrub.analyzer import apply_stage2
        from localscrub.llm import OllamaError

        extra: dict[str, object] = {}
        t0 = time.perf_counter()
        result = self.analyzer.analyze(text)
        t1 = time.perf_counter()
        extra["seconds_stage1"] = round(t1 - t0, 4)
        if self.stage2 is not None:
            failed = False
            for attempt in (1, 2):
                try:
                    result = apply_stage2(result, self.stage2, self.config)
                    break
                except OllamaError as exc:
                    if attempt == 2:
                        failed = True
                        # str(OllamaError) holds no note text (see llm.py)
                        warnings.warn(
                            f"stage 2 failed on note {index} after retry; scored without it: {exc}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
            extra["seconds_stage2"] = round(time.perf_counter() - t1, 4)
            extra["llm_attempts"] = attempt
            extra["llm_failed"] = failed
            stats = self.stage2.last_stats
            if stats is not None and not failed:
                extra["stage2_stats"] = {
                    k: getattr(stats, k)
                    for k in (
                        "items",
                        "located",
                        "unmatched",
                        "invalid",
                        "windows",
                        "calls",
                        "flagged",
                        "rechecked",
                    )
                }
        pred = NotePrediction(
            spans=tuple((e.type, e.start, e.end) for e in result.entities),
            removed=tuple((e.start, e.end) for e in result.entities),
        )
        return pred, extra


class PresidioSystem:
    """``scripts/bench_presidio.py``'s engine, threshold and type map, one note at a time."""

    def __init__(self, args: argparse.Namespace) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from bench_presidio import PRESIDIO_TO_LOCALSCRUB

        self.mapping = PRESIDIO_TO_LOCALSCRUB
        warnings.filterwarnings("ignore")
        from importlib.metadata import version

        from presidio_analyzer import AnalyzerEngine

        t0 = time.perf_counter()
        self.engine = AnalyzerEngine(default_score_threshold=args.score_threshold)
        self.engine.analyze(text="warm-up", language="en")
        self.meta: dict[str, object] = {
            "presidio": {
                "score_threshold": args.score_threshold,
                "presidio_analyzer": version("presidio-analyzer"),
                "spacy": version("spacy"),
                "en_core_web_lg": version("en-core-web-lg"),
                "load_seconds": round(time.perf_counter() - t0, 2),
                "type_map": {k: v.value for k, v in PRESIDIO_TO_LOCALSCRUB.items()},
            }
        }

    def predict(self, index: int, text: str) -> tuple[NotePrediction, dict[str, object]]:
        t0 = time.perf_counter()
        results = self.engine.analyze(text=text, language="en")
        spans: list[tuple[EntityType, int, int]] = []
        removed: list[tuple[int, int]] = []
        unmapped: Counter[str] = Counter()
        for r in results:
            removed.append((r.start, r.end))
            mapped = self.mapping.get(r.entity_type)
            if mapped is None:
                unmapped[r.entity_type] += 1
            else:
                spans.append((mapped, r.start, r.end))
        extra: dict[str, object] = {"seconds_stage1": round(time.perf_counter() - t0, 4)}
        if unmapped:
            extra["presidio_unmapped"] = dict(unmapped)
        return NotePrediction(spans=tuple(spans), removed=tuple(removed)), extra


class OpenMedNativeSystem:
    """OpenMed's own de-identification path, as an outside user runs it.

    ``openmed.deidentify(text, model_name=OPENMED_NER_MODEL, loader=loader)``
    with every other argument at its default (``method="mask"``, confidence
    0.7, smart merging, safety sweep, default policy) from the released PyPI
    package, loaded in an overlay (``uv run --with "openmed[hf]==..."``). The
    one shared ``ModelLoader`` is the documented way to reuse the warmed
    pipeline across calls; the output is identical to a fresh call.

    Removed intervals are what the masked output actually removes: each
    note's ``deidentified_text`` is rebuilt from the original text and the
    returned entities (offsets + ``redacted_text``); when the rebuild equals
    OpenMed's output, the entity intervals are exactly the masked text.
    ``deidentify()`` also strips trailing whitespace (a note's final newline);
    a rebuild that differs only by that tail counts as equal, with the tail
    added to the removed text. Any other difference stops the run.

    The model loads from the local cache with the Hub offline, and the run
    fails unless the loaded snapshot is the commit localscrub pins for the
    same checkpoint, so both OpenMed systems use the same weights.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        from importlib.metadata import version

        from localscrub.recognizers.ner import OPENMED_NER_MODEL, OPENMED_NER_REVISION

        os.environ["HF_HUB_OFFLINE"] = "1"  # before huggingface_hub is imported
        warnings.filterwarnings("ignore")
        try:
            from openmed import ModelLoader, deidentify
        except ImportError:
            raise SystemExit(
                "openmed-native needs the released package in an overlay: uv run --extra ner "
                '--with "openmed[hf]==4.0.0" python scripts/bench_spans.py ...'
            ) from None
        import torch
        import transformers

        self.model = OPENMED_NER_MODEL
        self.mapping = OPENMED_TO_LOCALSCRUB
        self.deidentify = deidentify
        self.loader = ModelLoader()
        t0 = time.perf_counter()
        self.deidentify("Warm-up.", model_name=self.model, loader=self.loader)
        load_seconds = round(time.perf_counter() - t0, 2)
        commit = None
        for pipe in getattr(self.loader, "_pipelines", {}).values():
            model = getattr(pipe, "model", None)
            commit = getattr(getattr(model, "config", None), "_commit_hash", None) or commit
        if commit != OPENMED_NER_REVISION:
            raise SystemExit(
                f"openmed loaded {self.model} at {commit}, not the pinned {OPENMED_NER_REVISION}"
            )
        self.meta: dict[str, object] = {
            "openmed": {
                "package": "openmed",
                "version": version("openmed"),
                "model": self.model,
                "revision": commit,
                "call": "openmed.deidentify(text, model_name=model, loader=ModelLoader()); "
                "all other arguments at their defaults",
                "method": "mask",
                "hf_hub_offline": True,
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "torch_threads": torch.get_num_threads(),
                "cuda_available": torch.cuda.is_available(),
                "load_seconds": load_seconds,
                "type_map": {k: v.value for k, v in OPENMED_TO_LOCALSCRUB.items()},
            }
        }

    def predict(self, index: int, text: str) -> tuple[NotePrediction, dict[str, object]]:
        t0 = time.perf_counter()
        result = self.deidentify(text, model_name=self.model, loader=self.loader)
        seconds = time.perf_counter() - t0
        entities = sorted(result.pii_entities, key=lambda e: (e.start, e.end))
        removed = [(e.start, e.end) for e in entities]
        output = result.deidentified_text
        rebuilt = rebuild_masked(text, entities)
        trimmed = 0
        if rebuilt is not None and rebuilt != output and rebuilt.rstrip() == output:
            # deidentify() strips trailing whitespace (a note's final newline):
            # that tail is removed text too
            trimmed = len(rebuilt) - len(output)
            removed.append((len(text) - trimmed, len(text)))
        if rebuilt is None or rebuilt[: len(rebuilt) - trimmed] != output:
            # an approximate character alignment proved unreliable (it shifted
            # interval edges); stop rather than score a guess
            raise SystemExit(
                f"note {index}: openmed's masked output is not the entity substitution; "
                "removed intervals cannot be taken from its entities"
            )
        spans: list[tuple[EntityType, int, int]] = []
        labels: Counter[str] = Counter()
        unmapped: Counter[str] = Counter()
        for e in entities:
            labels[e.label] += 1
            mapped = self.mapping.get(e.label)
            if mapped is None:
                unmapped[e.label] += 1
            else:
                spans.append((mapped, e.start, e.end))
        extra: dict[str, object] = {
            "seconds_stage1": round(seconds, 4),
            "openmed_labels": dict(labels),
            "openmed_rebuild_mismatch": False,  # a mismatch stops the run
            "openmed_trailing_ws_trimmed": trimmed,
        }
        if unmapped:
            extra["openmed_unmapped"] = dict(unmapped)
        return NotePrediction(spans=tuple(spans), removed=tuple(removed)), extra


def rebuild_masked(text: str, entities: Sequence) -> str | None:
    """``text`` with each entity's ``[start, end)`` replaced by its ``redacted_text``.

    ``entities`` sorted by start; None if two of them overlap (then the output
    cannot be a plain left-to-right substitution).
    """
    out: list[str] = []
    pos = 0
    for e in entities:
        if e.start < pos:
            return None
        out.append(text[pos : e.start])
        out.append(e.redacted_text or "")
        pos = e.end
    out.append(text[pos:])
    return "".join(out)


# --------------------------------------------------------------------------- run


def run_paths(out: Path, system: str, corpus: Path) -> dict[str, Path]:
    stem = corpus.name.removesuffix(".jsonl")
    folder = out / system
    return {
        "spans": folder / f"{stem}.spans.jsonl",
        "notes": folder / f"{stem}.notes.jsonl",
        "meta": folder / f"{stem}.meta.json",
    }


def _write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True))
            fh.write("\n")
    tmp.replace(path)


def _sources(corpus: Path) -> dict[str, int] | None:
    side = corpus.with_name(corpus.name.removesuffix(".jsonl") + ".sources.json")
    if not side.exists():
        return None
    return json.loads(side.read_text(encoding="utf-8"))


def cmd_run(args: argparse.Namespace) -> None:
    paths = run_paths(args.out, args.system, args.corpus)
    if args.skip_existing and paths["meta"].exists():
        print(f"skip {args.system} {args.corpus.name}: finished", flush=True)
        return
    paths["meta"].parent.mkdir(parents=True, exist_ok=True)
    paths["meta"].unlink(missing_ok=True)

    notes = read_corpus(args.corpus)
    if args.limit:
        notes = notes[: args.limit]
    if not notes:
        raise SystemExit(f"corpus {args.corpus} is empty")
    kind, seed = corpus_identity(args.corpus)
    sources = _sources(args.corpus)

    started = _now()
    t_load = time.perf_counter()
    if args.system == "presidio":
        system = PresidioSystem(args)
    elif args.system == "openmed-native":
        system = OpenMedNativeSystem(args)
    else:
        system = CascadeSystem(args.system, args)
    load_seconds = time.perf_counter() - t_load

    predictions: list[NotePrediction] = []
    span_rows: list[dict] = []
    note_rows: list[dict] = []
    t_run = time.perf_counter()
    for index, note in enumerate(notes):
        t0 = time.perf_counter()
        pred, extra = system.predict(index, note.text)
        seconds = time.perf_counter() - t0
        predictions.append(pred)
        outcome = match_note(note, pred)
        for i, span in enumerate(note.spans):
            span_rows.append(
                {
                    "corpus": kind,
                    "seed": seed,
                    "note_id": note.id,
                    "note_index": index,
                    "span_index": i,
                    "type": span.type.value,
                    "start": span.start,
                    "end": span.end,
                    "redacted": outcome["redacted"][i],
                    "redacted_alnum": outcome["redacted_alnum"][i],
                    "relaxed_hit": i in outcome["relaxed"],
                    "strict_hit": i in outcome["strict"],
                }
            )
        row: dict[str, object] = {
            "corpus": kind,
            "seed": seed,
            "note_id": note.id,
            "note_index": index,
            "note_type": note.note_type,
            "n_gold": len(note.spans),
            "n_pred": len(pred.spans),
            "n_removed": len(pred.removed),
            "n_removed_outside_gold": outcome["removed_outside_gold"],
            "fp_relaxed_on_gold": outcome["fp_relaxed_on_gold"],
            "fp_relaxed": sum(outcome["fp"][False].values()),
            "fp_strict": sum(outcome["fp"][True].values()),
            "fp_relaxed_by_type": {t.value: n for t, n in outcome["fp"][False].items()},
            "fp_strict_by_type": {t.value: n for t, n in outcome["fp"][True].items()},
            "seconds": round(seconds, 4),
            **extra,
        }
        if sources is not None:
            row["source_index"] = sources[note.id]
        note_rows.append(row)
        if args.progress and (index + 1) % args.progress == 0:
            elapsed = time.perf_counter() - t_run
            print(
                f"{args.system} {args.corpus.name}: {index + 1}/{len(notes)} notes, "
                f"{elapsed:.0f} s",
                flush=True,
            )
    run_seconds = time.perf_counter() - t_run

    llm_failures = sum(1 for r in note_rows if r.get("llm_failed"))
    report = score(notes, predictions)
    rebuilt = aggregate(span_rows, note_rows)
    check_against_score(report, rebuilt)

    _write_jsonl(paths["spans"], span_rows)
    _write_jsonl(paths["notes"], note_rows)
    per_note = [r["seconds"] for r in note_rows]
    meta: dict[str, object] = {
        "system": args.system,
        "corpus": kind,
        "seed": seed,
        "corpus_file": args.corpus.name,
        "corpus_sha256": _sha256(args.corpus),
        "limit": args.limit,
        "localscrub_version": __version__,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_src_clean": _git("status", "--porcelain", "--", "src") == "",
        "config": system.meta,
        "machine": machine_info(),
        "started": started,
        "finished": _now(),
        "load_seconds": round(load_seconds, 2),
        "run_seconds": round(run_seconds, 2),
        "seconds_per_note": {
            "mean": round(statistics.fmean(per_note), 4),
            "median": round(statistics.median(per_note), 4),
            "max": round(max(per_note), 4),
        },
        "llm_failures": llm_failures,
        "score_check": "per-span aggregate == localscrub.evaluation.score",
        "report": {**report.to_dict(), "llm_failures": llm_failures},
    }
    if args.system == "openmed-native":
        meta["openmed_rebuild_mismatches"] = sum(r["openmed_rebuild_mismatch"] for r in note_rows)
        labels: Counter[str] = Counter()
        for r in note_rows:
            labels.update(r["openmed_labels"])
        meta["openmed_label_counts"] = dict(labels.most_common())
    if args.system in LLM_SYSTEMS:
        stage2_s = [r["seconds_stage2"] for r in note_rows]
        meta["seconds_stage2_per_note"] = {
            "mean": round(statistics.fmean(stage2_s), 4),
            "median": round(statistics.median(stage2_s), 4),
            "max": round(max(stage2_s), 4),
        }
        meta["ollama_after"] = ollama_info(args.ollama_host, args.model)
    tmp = paths["meta"].with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp.replace(paths["meta"])
    print(
        f"{args.system} {args.corpus.name}: {len(notes)} notes, {report.total_gold} spans, "
        f"redaction recall {report.redaction_recall:.4f}, llm_failures {llm_failures}, "
        f"{run_seconds:.0f} s",
        flush=True,
    )


# --------------------------------------------------------------------------- prepare


def _mtsamples_sources(csv_path: Path, count: int, seed: int) -> dict[str, int]:
    """Note id -> index of its source transcript in the qualifying pool.

    Mirrors the first RNG draw of ``corpus.mtsamples.build_benchmark`` (no
    text is read beyond the pool size), so notes that reuse one transcript
    across seeds can be found. Checked against the corpus size below.
    """
    from localscrub.corpus.mtsamples import load_transcriptions

    pool = len(load_transcriptions(csv_path))
    rng = random.Random(seed)
    picks = sorted(rng.sample(range(pool), count))
    return {f"mts-{i:05d}": p for i, p in enumerate(picks)}


def cmd_prepare(args: argparse.Namespace) -> None:
    folder = args.out / "corpora"
    folder.mkdir(parents=True, exist_ok=True)
    cli = [sys.executable, "-m", "localscrub"]
    manifest: list[dict[str, object]] = []

    def record(path: Path, kind: str, seed: int | None, command: list[str]) -> None:
        notes = read_corpus(path)
        manifest.append(
            {
                "file": path.name,
                "corpus": kind,
                "seed": seed,
                "notes": len(notes),
                "spans": sum(len(n.spans) for n in notes),
                "sha256": _sha256(path),
                "command": " ".join(command),
            }
        )

    for seed in args.seeds:
        path = folder / f"template-s{seed}.jsonl"
        command = ["localscrub", "synth", "-n", str(args.count), "--seed", str(seed)]
        subprocess.run([*cli, *command[1:], "-o", str(path)], check=True)
        record(path, "template", seed, [*command, "-o", path.name])

    for seed in args.seeds:
        path = folder / f"mtsamples-s{seed}.jsonl"
        command = [
            "localscrub",
            "mtsamples",
            "-n",
            str(args.count),
            "--seed",
            str(seed),
            "--injections",
            str(MTSAMPLES_INJECTIONS),
        ]
        subprocess.run(
            [*cli, *command[1:], "--csv", str(MTSAMPLES_CSV), "-o", str(path)], check=True
        )
        sources = _mtsamples_sources(MTSAMPLES_CSV, args.count, seed)
        ids = [n.id for n in read_corpus(path)]
        if sorted(ids) != sorted(sources):
            raise SystemExit(f"{path.name}: source index replay does not match the note ids")
        path.with_name(f"mtsamples-s{seed}.sources.json").write_text(
            json.dumps(sources, indent=0), encoding="utf-8"
        )
        record(path, "mtsamples", seed, [*command, "-o", path.name])

    if _sha256(MEDDEID_SOURCE) != MEDDEID_SOURCE_SHA256:
        raise SystemExit(f"{MEDDEID_SOURCE} does not match the pinned MedDeID test.jsonl")
    path = folder / "meddeid-us-150.jsonl"
    script = REPO / "scripts/convert_meddeid.py"
    subprocess.run(
        [sys.executable, str(script), str(MEDDEID_SOURCE), str(path), "--locale", "en-US"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    record(
        path,
        "meddeid-us-150",
        None,
        [
            "python scripts/convert_meddeid.py data/benchmarks/meddeid-benchmark/test.jsonl",
            path.name,
            "--locale en-US",
        ],
    )
    reference = REPO / "data/corpora/meddeid-us-150.jsonl"
    same = reference.exists() and _sha256(reference) == _sha256(path)

    summary = {
        "created": _now(),
        "localscrub_version": __version__,
        "git_commit": _git("rev-parse", "HEAD"),
        "mtsamples_csv_sha256": _sha256(MTSAMPLES_CSV),
        "meddeid_test_sha256": MEDDEID_SOURCE_SHA256,
        "meddeid_matches_data_corpora_copy": same,
        "seeds": list(args.seeds),
        "corpora": manifest,
    }
    (folder / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for row in manifest:
        print(f"{row['file']}: {row['notes']} notes, {row['spans']} spans")
    print(f"MedDeID test copy identical to data/corpora/meddeid-us-150.jsonl: {same}")


# --------------------------------------------------------------------------- cli


def add_system_options(parser: argparse.ArgumentParser) -> None:
    from localscrub.llm import DEFAULT_HOST, DEFAULT_MODEL
    from localscrub.recognizers.ner import DEFAULT_NER_MODEL

    parser.add_argument("--threshold", type=float, default=0.8, help="accept threshold")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model for stage 2")
    parser.add_argument("--ollama-host", default=DEFAULT_HOST)
    parser.add_argument("--ner-backend", default="torch", choices=("torch", "onnx"))
    parser.add_argument("--ner-model", default=DEFAULT_NER_MODEL)
    parser.add_argument("--ner-revision", default=None)
    parser.add_argument("--offline", action="store_true", help="never download a model")
    parser.add_argument(
        "--score-threshold", type=float, default=0.35, help="Presidio threshold (bench_presidio)"
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="generate the rerun corpora")
    prep.add_argument("--out", type=Path, required=True, help="benchmark folder")
    prep.add_argument("--seeds", type=int, nargs="+", default=list(EVAL_SEEDS))
    prep.add_argument("--count", type=int, default=NOTES_PER_SEED)

    run = sub.add_parser("run", help="run one system over one corpus")
    run.add_argument("--corpus", type=Path, required=True)
    run.add_argument("--system", choices=SYSTEMS, required=True)
    run.add_argument("--out", type=Path, required=True, help="runs folder")
    run.add_argument("--limit", type=int, default=0, help="first N notes only (smoke test)")
    run.add_argument("--skip-existing", action="store_true", help="skip a finished run")
    run.add_argument("--progress", type=int, default=100, help="print every N notes (0: off)")
    add_system_options(run)

    args = parser.parse_args(argv)
    if args.command == "prepare":
        cmd_prepare(args)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
