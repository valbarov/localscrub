# localscrub

Local-first PHI/PII de-identification for clinical and free-form text.

Your data never leaves your machine: a fast rule/NER pass catches the obvious
identifiers, and a **local LLM** handles the context-dependent remainder — no
cloud APIs, no data crossing your trust boundary.

> **Status:** v0.2 — usable, honest about its limits, pre-1.0 API.
> New here? Start with the **[quickstart](docs/quickstart.md)**. Roadmap: [ROADMAP.md](ROADMAP.md).
> Changes per release: [CHANGELOG.md](CHANGELOG.md).

## Why

Existing options force a bad trade:

- **Cloud de-id APIs** — accurate, but you send the sensitive data out to get it scrubbed.
- **Local rule/NER tools** — private, but miss context-dependent PHI in free text
  ("the patient's sister works at the bakery on Elm Street").

localscrub runs a two-stage cascade entirely on your hardware: cheap detection for
the 90%+, a small fine-tuned local model for the ambiguous rest.

## Usage

```bash
localscrub scrub notes.txt                      # print redacted text
localscrub scrub notes.txt --json               # print the JSON entity report
localscrub scrub notes.txt -o clean.txt --report report.json
localscrub scrub --report-only < notes.txt      # detect without rewriting
localscrub scrub notes.txt --fail-on-detect     # CI gate: exit 3 if anything found
localscrub scrub notes.txt --llm                # + stage 2: local LLM via Ollama
localscrub scrub notes.txt --ner                # + pretrained clinical NER (CPU)
localscrub scrub notes.txt --ner --ner-backend onnx   # same model, int8 ONNX: ~3x faster
localscrub scrub notes.txt --ner --ner-model OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1  # 44M model, sharper names
localscrub scrub notes/ -r --out-dir clean/ --ner   # batch: a folder tree, model loaded once
localscrub scrub notes.txt --encoding cp1252        # input that is not UTF-8

localscrub synth -n 500 --seed 42 -o data/corpora/dev.jsonl   # synthetic eval corpus
localscrub synth -n 500 --seed 42 --diversify -o dev.jsonl    # + local-LLM paraphrase (Ollama)
localscrub mtsamples --fetch -n 100 --seed 42 -o mts.jsonl    # injection benchmark: real prose
localscrub eval data/corpora/dev.jsonl                        # per-entity precision/recall
localscrub --version                                          # or: python -m localscrub --version
```

The first `--ner` run downloads the NER model (pinned to a Hub commit) from
Hugging Face, once; after that, loading it makes no network request. `--offline`
turns a missing model into an error instead of a download. Pin any other
`--ner-model` with `--ner-revision <commit>`. What else can touch the
network, and when: [threat model](docs/threat-model.md#data-flows).

Exit codes: 0 success, 1 runtime failure (IO, model or Ollama; in batch mode,
any failed file), 2 usage error, 3 `--fail-on-detect` found something.
Batch-mode rules (no overwrite of inputs, failed files, what the summary
prints) and encodings: [quickstart](docs/quickstart.md#many-files-in-one-run).

Current accuracy numbers (including what stage 1 honestly cannot catch yet)
live in [docs/results.md](docs/results.md). On our benchmark of authentic
medical-transcription prose (2,500 notes), localscrub with the `[ner]` extra
fully redacts **99.5%** of planted identifiers on CPU, vs. **75%** for
Presidio, the standard rules-only baseline — measured by the same harness,
with 95% confidence intervals, reproducible locally:
[docs/benchmark.md](docs/benchmark.md). On an external synthetic test set
(MedDeID, seen during development), adding the local LLM raises that from 93.2% to 99.0%;
on a held-out MedDeID sample of 500 notes, from 94.0% to 99.2%.

Deploying on real clinical text? Read the trust-boundary and residual-risk
discussion first: [docs/threat-model.md](docs/threat-model.md).

Or from Python:

```python
from localscrub import scrub

result = scrub("Reach the patient at test@example.com.")
result.redacted      # 'Reach the patient at [EMAIL_1].'
result.entities      # (Entity(type=EMAIL, start=21, end=37, confidence=0.95, ...),)
result.escalations   # spans stage 1 couldn't settle — stage 2's work queue
```

Stage 1 (rules) currently detects: emails, phone/fax numbers, SSNs, credit
cards (Luhn-validated), IP addresses, URLs, dates and ages over 89,
labeled MRN / health-plan / account / license / accession / encounter
identifiers, and
names that fill a header field (`Patient: ...`, `Signed by: ...`). Uncertain
or ambiguous spans
are redacted fail-closed *and* flagged for stage-2 adjudication. The `[ner]`
extra (`pip install 'localscrub[ner]'`, then `--ner`) adds a pretrained
clinical NER model for person, facility, and employer names and places,
on CPU; `[ner-onnx]` with `--ner-backend onnx` runs the same model as an
int8 ONNX export, ~3× faster. Stage 2 (`--llm`, or
`scrub(text, stage2=LlmExtractor())`) runs a local Ollama model for
narrative identifiers and escalation adjudication; see
[ADR 0002](docs/decisions/0002-stage2-llm-interface.md) for its contract.

## Entity coverage

The entity taxonomy (`src/localscrub/entities.py`) names all 18 HIPAA Safe
Harbor identifier categories (45 CFR 164.514(b)(2)) plus credit cards,
passports, national IDs and secrets, but not all of them are detected.
By default stage 1 detects the 14 types listed above. Names in prose and
addresses, cities and ZIP codes need `--ner` or `--llm`. Vehicle, device
and biometric identifiers, passports, national IDs and secrets have no
rule or NER coverage; only stage 2 may return them, and that is not
measured. The per-type table with format limits is in
[docs/coverage.md](docs/coverage.md).

## Contributing and support

Bug reports and pull requests are welcome: see
[CONTRIBUTING.md](CONTRIBUTING.md). Where to ask questions, what response to
expect and supported versions are in [SUPPORT.md](SUPPORT.md); how to
report a security problem is in [SECURITY.md](SECURITY.md). Never post real
patient data in an issue.

## License

Apache-2.0 — see [LICENSE](LICENSE).
