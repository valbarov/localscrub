# Quickstart

localscrub removes PHI/PII from text without the text ever leaving your
machine. Five minutes from install to a redacted note, in three tiers — each
tier adds accuracy and cost, and you can stop at any of them.

## Tier 0 — rules only (pure Python, microseconds)

```bash
pip install localscrub
```

```bash
$ echo "Pt reachable at (555) 014-2367, MRN 4821937, seen 03/14/2024." | localscrub scrub
Pt reachable at [PHONE_1], MRN [MRN_1], seen [DATE_1].
```

This tier catches structured identifiers — phones, faxes, emails, SSNs,
MRNs, health-plan and account numbers, dates, ages over 89, URLs, IPs,
credit cards, and names that fill a header field (`Patient: ...`) — with
calibrated confidence, and **fail-closed handling of
what it can't settle**: ambiguous spans are redacted *and* flagged for
stage-2 review rather than silently passed through.

What it does **not** catch: person names and addresses in running prose.
That is a design decision (see [ADR 0001](decisions/0001-stage1-engine.md)),
not an oversight — those need a model, and models are optional extras here.
The honest per-entity numbers for every tier live in [results.md](results.md).

## Tier 1 — + clinical NER (CPU, ~200 ms/note) — recommended

```bash
pip install 'localscrub[ner]'
```

```bash
localscrub scrub note.txt --ner
```

Adds `obi/deid_roberta_i2b2` — a 355M-parameter (RoBERTa-large) token
classifier trained on the i2b2 de-identification task — for names and places,
on CPU. On our benchmark of authentic medical-transcription prose this tier
fully redacts **99.5%** of planted identifiers ([benchmark.md](benchmark.md)).
Its weak spot there is addresses (90.7% fully redacted).

The first `--ner` run downloads the model (~1.4 GB) from Hugging Face into
the usual Hugging Face cache, and says so on stderr. The weights are pinned
to one Hub commit (`78f2152eb93d…`), so a new upload to the repo cannot
change what is redacted. Once the model is in the cache, loading it makes no
network request at all: no update check, no metadata call. Add `--offline`
(or set `HF_HUB_OFFLINE=1`) to make a missing model an error instead of a
download, e.g. on an air-gapped host where you copied the cache in.

### Faster on CPU: the ONNX int8 backend

```bash
pip install 'localscrub[ner-onnx]'
localscrub scrub note.txt --ner --ner-backend onnx
```

Same model, same scores, ~3× faster and half the RAM: the first run exports
the model to int8 ONNX (a few minutes, once, from the cached weights, with no
network access) into `~/.cache/localscrub/onnx` (override with
`LOCALSCRUB_CACHE`), in a folder named after the model and the commit it was
built from; later runs load it from there. A different revision gets its own
export, never an old one. From Python: `NerRecognizer(backend="onnx")`, or
pass the export directory as `model=`. The `torch` backend stays the default.

### Smaller and sharper: the OpenMed 44M model

```bash
localscrub scrub note.txt --ner --ner-model OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1
```

`--ner-model` accepts any Hugging Face token-classification checkpoint whose
label set localscrub knows (i2b2-style, or the Nemotron-PII labels of the
`OpenMed/OpenMed-PII-*` family, Apache-2.0). Only name and place labels are
used; regex keeps the structured types. On the MTSamples benchmark the 44M
DeBERTa-v3-small model fully redacts 100% of planted identifiers (99.5% for
the default) with *better* name precision (≥0.91 vs ≥0.79), at about half
the default's time per note and with no export step. On the external
MedDeID test set it misses more names, and its redaction recall is 83.9%
against 93.2% for the default; on a held-out MedDeID sample, 83.7% against
94.0% ([results.md](results.md)). Do not combine it with
`--ner-backend onnx`: int8 quantization costs this model ~0.5–1% redaction
recall ([benchmark.md](benchmark.md)). Python: `NerRecognizer(model=...)`,
or `label_map=` for a label set localscrub does not know.

This model is pinned to a Hub commit too. Any other Hub model is not: without
`--ner-revision` it is whatever the repo's `main` branch holds when you first
download it (later runs reuse that cached copy). Pin it with
`--ner-revision <full commit hash>` (`NerRecognizer(model=..., revision=...)`);
the revision also overrides the built-in pins.

## Tier 2 — + local LLM (GPU, seconds/note)

Requires [Ollama](https://ollama.com) running locally with a model pulled
(default `phi4:14b`, a 9.1 GB download that fits a 16 GB GPU):

```bash
ollama pull phi4:14b
localscrub scrub note.txt --ner --llm
```

`--model` takes any other Ollama model. `gemma4:12b` is 30% to 45% faster
with a little less recall; `qwen3:14b` was the default up to 0.3.1. The
measured comparison is in
[ADR 0003](decisions/0003-stage2-default-model.md).

Stage 2 reads the note once more, extracts context-dependent identifiers the
rules and NER can miss ("the patient's sister works at the bakery on Elm
Street"), and adjudicates every span stage 1 escalated. Detections merge
additively — a model can never overrule or un-redact a rule hit
([ADR 0002](decisions/0002-stage2-llm-interface.md)).

A note up to about 6,500 characters is one model call. A longer note is
read in overlapping windows, one call each, so it costs more time:
`stage 2: note split into 3 windows` on stderr tells you when that
happened. The first call does not list the spans stage 1 escalated; if its
reply does not cover one of them, a second call asks about the spans left
(one more call per window that holds one). No part of a note is skipped
silently: if Ollama reports that a window's prompt or reply did not fit,
that window is read again in smaller pieces, and if it still does not fit,
the run fails with exit code 1.

Every stage-2 prompt contains the note text. `--ollama-host` can point at
another machine (a GPU box on your LAN), but then the note text travels over
the network to it, in clear text over `http://`. localscrub prints a warning
whenever the host is not `localhost` or a loopback address.

## Outputs that aren't just redacted text

```bash
localscrub scrub note.txt --json               # entity report: type, span, confidence, stage
localscrub scrub note.txt --report-only        # detect without rewriting
localscrub scrub note.txt --audit audit.jsonl  # append-only audit log (offsets, no text)
localscrub scrub note.txt --fail-on-detect     # CI gate: exit 3 if anything found
```

## Many files in one run

Give `scrub` a folder (or several files) and an output folder. The analyzer,
the NER model and the stage-2 client are built once for the whole run, so
`--ner` and `--llm` do not reload a model per file:

```bash
localscrub scrub notes/ --out-dir clean/                    # notes/*.txt -> clean/*.txt
localscrub scrub notes/ -r --glob '*.md' --out-dir clean/   # subfolders too, other pattern
localscrub scrub a.txt b.txt --out-dir clean/ --reports --audits --ner
localscrub scrub notes/ -r --report-only --fail-on-detect   # CI gate over a tree, writes nothing
```

The rules:

- Each output keeps its name relative to the input folder (`notes/2024/x.txt`
  becomes `clean/2024/x.txt`). Folders are scanned with `--glob` (default
  `*.txt`); `-r`/`--recursive` adds subfolders.
- `--reports` writes `<name>.report.json` and `--audits` appends to
  `<name>.audit.jsonl`, next to each output. `--out`, `--report`, `--audit`
  and `--json` are for one input and are refused in batch mode.
- localscrub never overwrites an input: an output folder equal to the input
  folder, or any output path that is also an input, is refused (exit 2). An
  output folder inside the input tree is left out of the scan, so a second
  run does not scrub its own outputs.
- A file that fails (unreadable, wrong encoding, stage-2 error) is reported
  on stderr and skipped; the run goes on. Every file is written under a
  temporary name and renamed at the end, so a failed file leaves nothing in
  the output folder. If any file failed, the run exits 1.
- File names can be PHI too. The summary line on stderr holds counts only:
  `3 of 4 files scrubbed, 1 failed; 12 entities, 2 escalations`. An error
  line names the file it is about (on your terminal). A batch audit log
  has `"source": null`: it stays free of text and file names. A batch
  report's `source` is the relative name; the report already holds the
  identifier text, so keep it as safe as the notes.

## Encodings

Files are read as UTF-8, and a leading byte-order mark is dropped. For
other encodings, say so; a file that does not decode stops with the byte
offset of the first bad byte, never with its text:

```bash
localscrub scrub old-export.txt --encoding cp1252
```

Text on stdin uses your console's encoding unless you pass `--encoding`.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success. |
| 1 | Runtime failure: an input or output cannot be read or written, the NER model cannot load (or is not cached under `--offline`), the Ollama backend fails; in batch mode, any file failed. |
| 2 | Usage error: a bad option value (`--threshold` below 0.4, an unknown `--encoding`, an `--ollama-host` that is not an http(s) URL) or a bad combination (`--ner-revision` with a local `--ner-model` folder). |
| 3 | `--fail-on-detect` found something. A failure (1) wins over 3. |

Errors are one line on stderr. They name the option or path and the reason,
never note text or model replies. `localscrub --version` (or
`python -m localscrub --version`) prints the installed version.

From Python:

```python
from localscrub import scrub

result = scrub("Reach the patient at test@example.com.")
result.redacted      # 'Reach the patient at [EMAIL_1].'
result.entities      # (Entity(type=EMAIL, start=21, end=37, confidence=0.95, ...),)
result.escalations   # spans stage 1 couldn't settle — stage 2's work queue
```

## Check it against your own threat model

Every accuracy claim above is reproducible on your machine:

```bash
localscrub synth -n 500 --seed 42 -o eval.jsonl   # synthetic notes, exact gold spans
localscrub eval eval.jsonl --ner                  # per-entity precision/recall table
```

Then read [threat-model.md](threat-model.md) for what localscrub defends
against, what it explicitly does not, and why "review and attest" is still
your job.
