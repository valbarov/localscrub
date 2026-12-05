# Roadmap

## Architecture — the cascade

```
text ──> Stage 1: fast & wide (CPU, ~µs/doc)
         regex + dictionaries + small NER
         → catches obvious 90–95%; flags ambiguous spans/docs
     ──> Stage 2: narrow & smart (GPU, only ~10–20% of volume)
         local LLM (fine-tuned small open-weights model)
         → context-dependent PHI, unusual formats, clinical narrative
     ──> Output: redacted text + entity report (type, span, confidence, stage)
         + audit log (what was redacted and why)
```

Model backend is pluggable:

- `ollama` — default and, for now, the only backend: runs entirely on your machine
- `vllm` — planned: production throughput (continuous batching, quantized weights)
- `bedrock` — planned, optional adapter for AWS-native teams (explicitly **not**
  local; see the [threat model](docs/threat-model.md#data-flows))

## Non-goals (v1)

- No claim of HIPAA Safe Harbor certification — localscrub reduces the problem to
  review-and-attest; residual-risk sign-off stays human.
- No cloud-hosted SaaS offering.
- No images/audio/DICOM — text only.
- English-only.
- No training or evaluation on real PHI, ever.

## Milestones

### M0 — skeleton ✅
- [x] Package layout, `pyproject.toml`, CI (ruff + pytest), Apache-2.0 license;
      CI now also checks formatting, runs on Linux and Windows with Python 3.12
      and 3.13, and smoke-tests the built wheel
- [x] Entity taxonomy: the 18 HIPAA Safe Harbor categories + generic PII set
      (taxonomy only; detection per type in [docs/coverage.md](docs/coverage.md))

### M1 — stage 1: rules & NER ✅
- [x] Stage-1 engine decision → in-house recognizers, no Presidio dependency
      ([ADR 0001](docs/decisions/0001-stage1-engine.md))
- [x] Regex + dictionary recognizers for structured identifiers
      (SSN, MRN, phone/fax, email, dates/ages, URL, IP, credit card, accounts,
      health-plan, license and accession numbers, header-field names); format
      variants such as partial dates, international numbers and `Last, First`
      names; linear time on large input. Per-type limits in
      [docs/coverage.md](docs/coverage.md)
- [x] Ambiguity scoring: confidence bands + overlap adjudication; uncertain spans
      are redacted fail-closed and escalated to stage 2; partly overlapping
      spans are redacted as their union
- [x] CLI: `localscrub scrub file.txt` → redacted text + JSON entity report
      (+ `--report-only`, `--fail-on-detect`, JSONL audit log); batch mode
      (`--out-dir`), `--encoding`, `--version`, documented exit codes
- [x] Optional `[ner]` extra: pretrained clinical NER recognizer for NAME/GEO
      (`obi/deid_roberta_i2b2`, CPU; landed with M2 — chosen over plain spaCy because
      it is trained on the i2b2 de-id task itself); pinned to a Hub commit,
      loads from the cache with no network access, `--offline`

### M2 — stage 2: local LLM + evaluation ✅ (i2b2 item pending upstream availability)
- [x] Synthetic corpus generator (fake clinical notes with planted entities, scored ground
      truth): `localscrub synth` emits JSONL with exact gold spans; optional `--diversify`
      paraphrases prose with a local Ollama model, fail-closed on span damage
- [x] MTSamples-injection benchmark: synthetic PHI planted at known positions in public
      medical-transcription samples → authentic prose, perfect ground truth, fully
      reproducible (`localscrub mtsamples --fetch`; CSV pinned by SHA-256, never
      redistributed; recall is exact, precision a lower bound — see docs/results.md)
- [ ] i2b2/n2c2 2014 de-identification corpus for literature-comparable numbers
      (currently unavailable upstream; evaluation-only when obtainable, never redistributed)
- [x] Ollama backend: verbatim-snippet extraction + escalation adjudication, additive
      fail-closed merge ([ADR 0002](docs/decisions/0002-stage2-llm-interface.md));
      `localscrub scrub --llm`, `localscrub eval --llm`; tolerant snippet
      matching (letter case, line breaks, word boundaries) and overlapping
      windows for long notes, never a silent cut
- [x] Eval harness: per-entity precision/recall on every change (regression floors in
      `tests/test_evaluation.py`); results table in [docs/results.md](docs/results.md)
- [x] LoRA fine-tune recipe on synthetic data, with before/after numbers
      ([docs/finetune.md](docs/finetune.md)): base 1.7B unparseable on 35/35 notes →
      tuned 0/80, MTSamples redaction recall 0.61 → 0.92

### M3 — releases and published benchmark (v0.1.0 – v0.2.1)
- [x] Quickstart docs ([docs/quickstart.md](docs/quickstart.md)), honest accuracy
      table ([docs/results.md](docs/results.md)), threat-model / trust-boundary
      doc ([docs/threat-model.md](docs/threat-model.md))
- [x] PyPI release — [pypi.org/project/localscrub](https://pypi.org/project/localscrub/):
      v0.1.0, v0.2.0 (`--ner-backend onnx`, `--ner-model`), v0.2.1 (maintenance).
      Per-release changes in [CHANGELOG.md](CHANGELOG.md); a `v*` tag runs the
      release workflow (build, GitHub release, PyPI trusted publishing)
- [ ] Published benchmark: localscrub vs. rules-only vs. cloud APIs
      (accuracy, latency, cost, and where your data goes) — Presidio baseline
      and the localscrub legs, LLM included, at full size done
      ([docs/benchmark.md](docs/benchmark.md), `scripts/bench_presidio.py`,
      `bench` dependency group); pending: a rerun of the localscrub rows after
      the 2026-12 detection fixes (**the LLM rows need the local GPU**), cloud
      API legs (needs provider accounts)

### Later
- [ ] vLLM throughput mode, stream-processing consumer (log pipelines)
- [ ] Additional fine-tuning recipes and faster processing paths
