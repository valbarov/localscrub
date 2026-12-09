r"""Resumable driver: run systems over every prepared corpus with scripts/bench_spans.py.

Skips each (system, corpus) whose ``.meta.json`` exists, so an interrupted
run picks up at the first unfinished corpus file (a half-done file is redone
from its first note). One subprocess per run; logs go to ``<bench>/logs/``.

CPU systems (stage 1, stage 1 + NER on CPU, Presidio):

    uv run --extra ner --group bench python scripts/bench_all.py \
        data/benchmarks/2026-12-07-stats --systems presidio stage1 ner

The OpenMed 44M checkpoint, inside localscrub's NER tier and through
OpenMed's own ``deidentify()`` (the released package in an overlay, never in
the project environment; one system per driver call, so their CPU timings
do not overlap):

    uv run --extra ner --group bench python scripts/bench_all.py \
        data/benchmarks/2026-12-07-stats --systems ner-openmed
    uv run --extra ner --with "openmed[hf]==4.0.0" python scripts/bench_all.py \
        data/benchmarks/2026-12-07-stats --systems openmed-native

Overnight GPU run, both LLM systems at 0.4.0 defaults (phi4:14b via Ollama):

    uv run --extra ner python scripts/bench_all.py \
        data/benchmarks/2026-12-07-stats --systems llm ner-llm

Before an LLM system starts, the driver checks that Ollama answers, that the
model is present, and that it loads 100% on the GPU (a partial CPU offload
makes every timing meaningless and the run many times longer); it stops
otherwise unless ``--allow-cpu`` is given.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "bench_spans.py"
LLM_SYSTEMS = ("llm", "ner-llm")
#: cheap corpora first, so a smoke of each system finishes early
ORDER = ("meddeid-us-150", "template", "mtsamples")


def corpora(bench: Path) -> list[Path]:
    files = sorted((bench / "corpora").glob("*.jsonl"))

    def key(path: Path) -> tuple[int, str]:
        stem = path.name.removesuffix(".jsonl")
        rank = next((i for i, kind in enumerate(ORDER) if stem.startswith(kind)), len(ORDER))
        return rank, stem

    return sorted(files, key=key)


def _api(host: str, path: str, payload: dict | None = None, timeout: float = 900.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        host.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def preflight(host: str, model: str, allow_cpu: bool) -> None:
    """Exit unless Ollama is up, has ``model`` and holds it fully in GPU memory."""
    try:
        version = _api(host, "/api/version", timeout=10).get("version")
        names = {m.get("name") for m in _api(host, "/api/tags", timeout=10).get("models", [])}
    except OSError as exc:
        raise SystemExit(f"Ollama at {host} does not answer ({exc}); start it first") from None
    if model not in names:
        raise SystemExit(f"Ollama {version} has no {model}; run: ollama pull {model}")
    # load with the num_ctx stage 2 uses, so the size reported is the run's
    _api(
        host,
        "/api/generate",
        {
            "model": model,
            "prompt": "ok",
            "stream": False,
            "options": {"num_ctx": 8192, "num_predict": 1},
        },
    )
    row = next((m for m in _api(host, "/api/ps").get("models", []) if m.get("name") == model), None)
    size = (row or {}).get("size") or 0
    vram = (row or {}).get("size_vram") or 0
    share = vram / size if size else 0.0
    gib = size / 2**30
    print(f"Ollama {version}, {model}: {share:.0%} of {gib:.1f} GiB on the GPU", flush=True)
    if share < 0.999 and not allow_cpu:
        raise SystemExit(
            f"{model} is only {share:.0%} on the GPU: turn the NVIDIA GPU on, restart Ollama, "
            "and run again (or pass --allow-cpu)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("bench", type=Path, help="benchmark folder with corpora/ (from prepare)")
    parser.add_argument("--systems", nargs="+", default=list(LLM_SYSTEMS))
    parser.add_argument("--only", nargs="*", default=None, help="corpus stems to run (default all)")
    parser.add_argument("--model", default=None, help="stage-2 model (default: localscrub's)")
    parser.add_argument("--ollama-host", default="http://localhost:11434")
    parser.add_argument("--allow-cpu", action="store_true", help="run LLM systems off the GPU")
    parser.add_argument("--dry-run", action="store_true", help="list pending runs and exit")
    args = parser.parse_args()

    from localscrub.llm import DEFAULT_MODEL

    model = args.model or DEFAULT_MODEL
    runs_dir = args.bench / "runs"
    logs = args.bench / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    files = corpora(args.bench)
    if args.only:
        files = [f for f in files if f.name.removesuffix(".jsonl") in set(args.only)]
    if not files:
        raise SystemExit(f"no corpora in {args.bench / 'corpora'}; run bench_spans.py prepare")

    pending = [
        (system, path)
        for system in args.systems
        for path in files
        if not (runs_dir / system / f"{path.name.removesuffix('.jsonl')}.meta.json").exists()
    ]
    print(f"{len(pending)} pending runs of {len(args.systems) * len(files)}", flush=True)
    if args.dry_run:
        for system, path in pending:
            print(f"  {system} {path.name}")
        return
    if any(system in LLM_SYSTEMS for system, _ in pending):
        preflight(args.ollama_host, model, args.allow_cpu)

    failures = 0
    for n, (system, path) in enumerate(pending, 1):
        stem = path.name.removesuffix(".jsonl")
        command = [
            sys.executable,
            str(RUNNER),
            "run",
            "--corpus",
            str(path),
            "--system",
            system,
            "--out",
            str(runs_dir),
            "--skip-existing",
        ]
        if system in LLM_SYSTEMS:
            command += ["--model", model, "--ollama-host", args.ollama_host]
        print(f"[{n}/{len(pending)}] {system} {path.name} ...", flush=True)
        t0 = time.time()
        with (logs / f"{system}-{stem}.err").open("w", encoding="utf-8") as err:
            code = subprocess.run(command, stderr=err).returncode
        status = "ok" if code == 0 else f"FAILED (exit {code})"
        print(f"[{n}/{len(pending)}] {system} {path.name}: {status}, {time.time() - t0:.0f} s")
        with (logs / "driver.log").open("a", encoding="utf-8") as log:
            log.write(f"{system} {stem} exit={code} seconds={time.time() - t0:.1f}\n")
        failures += code != 0
    if failures:
        raise SystemExit(f"{failures} runs failed; see {logs}")


if __name__ == "__main__":
    main()
