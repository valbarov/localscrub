# Benchmark: localscrub vs. rules-only vs. cloud

The comparison this project exists to win — and to report honestly where it
doesn't. Everything here runs on one machine, on public or synthetic data,
and is exactly reproducible.

Current numbers: localscrub 0.4.0, measured 2026-12-07 on 5 seeds × 500
notes per generated corpus plus the 150-note MedDeID en-US test set, with
95% bootstrap confidence intervals. This page is the summary; the method,
all paired comparisons, per-type weak spots, the prompt-injection
experiment and the exact commands are in [results.md](results.md). The
single-seed tables this page showed before are under
[Historical results](#historical-results-before-040-one-seed-no-confidence-intervals).

## Systems compared

| system | id in results.md | what it is | where your data goes |
|---|---|---|---|
| **Presidio** (`presidio-analyzer` 2.2.364, default recognizers, spaCy `en_core_web_lg`, score ≥ 0.35) | `presidio` | the standard open-source rules-only baseline (ADR 0001: a benchmark baseline, never a runtime dependency) | stays local |
| **OpenMed, its own pipeline** (openmed 4.0.0 from PyPI, `deidentify()` with its defaults) | `openmed-native` | the `OpenMed-PII-SuperClinical-Small-44M-v1` checkpoint run the way an OpenMed user runs it | stays local |
| **localscrub stage 1** | `stage1` | in-house regex/dictionary/checksum recognizers, pure Python | stays local |
| **localscrub stage 1 + NER** | `ner` | + `obi/deid_roberta_i2b2`, a 355M-param (RoBERTa-large) token classifier (`[ner]` extra), CPU | stays local |
| **localscrub stage 1 + OpenMed 44M** | `ner-openmed` | `--ner-model OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1`: the same checkpoint and Hub commit as `openmed-native`, inside localscrub's NER tier (name and place labels only), CPU | stays local |
| **localscrub stage 1 + LLM** | `llm` | + stage-2 local LLM (Ollama, `phi4:14b`, the default since 0.4.0, see [ADR 0003](decisions/0003-stage2-default-model.md)) | stays local (your GPU) |
| **localscrub cascade (NER + LLM)** | `ner-llm` | stage 1 + NER + stage 2 for narrative PHI and escalation adjudication | stays local (your GPU) |
| **localscrub stage 1 + NER (onnx)** | not in the 0.4.0 runs | the default NER model as an int8 ONNX export via onnxruntime (`[ner-onnx]` extra, `--ner-backend onnx`), CPU; historical numbers below | stays local |
| **cloud de-id APIs** | not measured | commercial PHI-detection endpoints | **leaves your machine** — the text to be scrubbed is sent to the provider |

**OpenMed is benchmarked twice, on purpose.** `ner-openmed` measures the
checkpoint as a localscrub NER model; `openmed-native` measures it through
OpenMed's own pipeline, with the released package in a separate overlay
(`uv run --with "openmed[hf]==4.0.0"`), never in the project environment.
Both load the same weights at the same commit, so the difference between
them is the pipeline, not the model.

All systems are scored by the same harness (`localscrub.evaluation.score`):
identical one-to-one span matching, identical redaction-recall definition.
**Redaction recall** — the fraction of gold spans whose every character is
removed from the output — is the headline safety number; a partial detection
that leaves half an address in the text does not count. The per-span runner
(`scripts/bench_spans.py`) checks every run against that function.

Presidio type mapping, and what its typed metrics can and cannot be blamed
for, is documented at the top of `scripts/bench_presidio.py` (short version:
unmapped Presidio types still get redaction credit — scoring generosity
always leans toward the baseline, never toward us). OpenMed's labels map the
same way (`OPENMED_TO_LOCALSCRUB` in `scripts/bench_spans.py`): everything
it masks counts toward redaction recall, and labels with no localscrub type
(ages, genders, times, ...) are left out of the typed metrics.

## Method in short

- **Corpora**: template (`localscrub synth`, seeds 1–5, 2,500 notes),
  MTSamples injection (synthetic identifiers in public transcription prose,
  seeds 1–5, 2,500 notes), MedDeID en-US test split (150 synthetic notes,
  CC BY 4.0; external, but seen during development: recognizer fixes in
  commits `a04ef98` and `bf7ff1a` and the stage-2 model choice in
  `9bae861` used it, so its numbers may favor localscrub; details in
  [results.md](results.md#method)); and a held-out MedDeID sample (500
  notes never used in development, see
  [below](#held-out-meddeid-sample-localscrub-041-2026-12-09)).
- **Statistics**: 95% percentile bootstrap, 10,000 resamples, the note as
  the resampling unit (stratified by seed); comparisons are paired on the
  same notes.
- **MTSamples precision is a lower bound** for every system: the public
  transcripts contain their own name- and date-like strings that are not in
  the injected gold.
- **Limits**: synthetic or injected identifiers only (MedDeID is synthetic
  too), no i2b2/n2c2 evaluation, one machine, and one local model at
  temperature 0 for the LLM rows. Details in
  [results.md](results.md#limits).

## Reproduce

```bash
uv run python scripts/bench_spans.py prepare --out data/benchmarks/2026-12-07-stats
uv run --extra ner --group bench python scripts/bench_all.py data/benchmarks/2026-12-07-stats --systems presidio stage1 ner
uv run --extra ner --group bench python scripts/bench_all.py data/benchmarks/2026-12-07-stats --systems ner-openmed
uv run --extra ner --with "openmed[hf]==4.0.0" python scripts/bench_all.py data/benchmarks/2026-12-07-stats --systems openmed-native
uv run --extra ner python scripts/bench_all.py data/benchmarks/2026-12-07-stats --systems llm ner-llm   # GPU
uv run --extra ner python scripts/bench_ci.py data/benchmarks/2026-12-07-stats
```

Sources to download first, GPU and Ollama needs, and run times:
[results.md, How to reproduce](results.md#how-to-reproduce).

## Results (localscrub 0.4.0, 2026-12-07)

Redaction recall [95% CI]:

| system | template (2,500 notes) | MTSamples (2,500 notes) | MedDeID test (150 notes) |
|---|---|---|---|
| Presidio | 0.777 [0.773, 0.781] | 0.750 [0.745, 0.754] | 0.542 [0.507, 0.578] |
| OpenMed, own pipeline | 0.597 [0.593, 0.602] | 0.621 [0.616, 0.627] | 0.441 [0.406, 0.476] |
| localscrub stage 1 | 0.729 [0.725, 0.734] | 0.765 [0.760, 0.771] | 0.589 [0.556, 0.622] |
| localscrub stage 1 + NER | 0.998 [0.998, 0.999] | 0.995 [0.994, 0.996] | 0.932 [0.914, 0.948] |
| localscrub stage 1 + OpenMed 44M | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | 0.839 [0.814, 0.864] |
| localscrub stage 1 + LLM | 0.969 [0.967, 0.970] | 0.993 [0.991, 0.994] | 0.955 [0.940, 0.968] |
| localscrub cascade (NER + LLM) | **0.999 [0.999, 1.000]** | **0.999 [0.999, 1.000]** | **0.990 [0.982, 0.996]** |

Relaxed precision [95% CI] († lower bound):

| system | template | MTSamples† | MedDeID test |
|---|---|---|---|
| Presidio | 0.656 [0.652, 0.661] | ≥0.452 [0.445, 0.460] | 0.385 [0.360, 0.411] |
| OpenMed, own pipeline | 0.627 [0.624, 0.631] | ≥0.588 [0.583, 0.593] | 0.588 [0.565, 0.613] |
| localscrub stage 1 | 1.000 [1.000, 1.000] | ≥0.929 [0.922, 0.937] | 0.987 [0.975, 0.998] |
| localscrub stage 1 + NER | 0.983 [0.981, 0.984] | ≥0.861 [0.853, 0.869] | 0.946 [0.930, 0.961] |
| localscrub stage 1 + OpenMed 44M | 0.952 [0.951, 0.954] | ≥0.903 [0.897, 0.910] | 0.923 [0.904, 0.942] |
| localscrub stage 1 + LLM | 0.970 [0.967, 0.972] | ≥0.764 [0.750, 0.778] | 0.778 [0.730, 0.826] |
| localscrub cascade (NER + LLM) | 0.961 [0.959, 0.963] | ≥0.747 [0.733, 0.761] | 0.730 [0.670, 0.787] |

Median seconds per note: Presidio 0.04–0.12, OpenMed's pipeline 0.16–0.59,
stage 1 ≤ 0.004, stage 1 + NER 0.30–1.42 and stage 1 + OpenMed 44M
0.23–0.68 on the CPU; stage 1 + LLM 5.0–6.7 and the cascade 6.4–7.5 on an
RTX 5080 Laptop GPU (16 GB). Timings are rough: one laptop, some CPU runs on
battery.

## Held-out MedDeID sample (localscrub 0.4.1, 2026-12-09)

The MedDeID test set above was seen during development. To check whether
that flattered localscrub, 500 en-US notes (2,613 gold spans) were drawn
with a fixed seed from a separate MedDeID release, the
[English synthetic corpus](https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus)
(CC BY 4.0). No development run had used these notes. A 200-note subset
that may have been looked at was left out, and the sample was frozen before
any system ran. Same systems and settings, localscrub 0.4.1.

| system | redaction recall [95% CI] | relaxed precision [95% CI] |
|---|---|---|
| Presidio | 0.546 [0.528, 0.564] | 0.397 [0.384, 0.411] |
| OpenMed, own pipeline | 0.419 [0.401, 0.437] | 0.583 [0.571, 0.596] |
| localscrub stage 1 | 0.590 [0.572, 0.608] | 0.997 [0.994, 0.999] |
| localscrub stage 1 + NER | 0.940 [0.930, 0.949] | 0.959 [0.951, 0.966] |
| localscrub stage 1 + OpenMed 44M | 0.837 [0.823, 0.851] | 0.917 [0.905, 0.927] |
| localscrub stage 1 + LLM | 0.956 [0.948, 0.963] | 0.758 [0.721, 0.794] |
| localscrub cascade (NER + LLM) | **0.992 [0.988, 0.995]** | 0.752 [0.718, 0.785] |

The numbers match the exposed set. Held-out minus exposed redaction recall
is +0.0014 [-0.0370, +0.0400] for stage 1, +0.0077 [-0.0117, +0.0282] for
NER and +0.0019 [-0.0056, +0.0101] for the cascade. Every MedDeID
conclusion below holds on the held-out sample. Paired differences and
method: [results.md](results.md#held-out-meddeid-sample-localscrub-041-2026-12-09).

## Stage-1 label rules on unseen corpora (localscrub 0.4.2, 2026-12-15)

0.4.2 widens the stage-1 rules for labeled record, plan and encounter
numbers and for dates. The gaps were found on the public ASQ-PHI queries, so
the rules were then checked, old code against new, on three public
synthetic corpora that no development run had used. Stage 1 only:

| corpus | label | gold spans | redacted, old | redacted, new |
|---|---|---|---|---|
| Multilingual clinical de-id benchmark, English (150 letters) | `ID` | 375 | 0.413 | 0.747 |
| Medical PII multilingual, English (2,225 documents) | `MEDICALRECORDNUM` | 1,881 | 0.233 | 0.523 |
| Outis synthetic PHI, train (115,615 notes) | `MRN` | 43,507 | 0.521 | 0.753 |
| Outis synthetic PHI, train | `ID` | 71,288 | 0.206 | 0.411 |

No gold span was lost on any corpus. 40 new spans fall outside the gold,
against more than 29,000 new spans on it; 39 of them come from the bare
`ID:` rule, which is escalated and cannot tell a patient's ID from the ID of
an organization or a document. On ASQ-PHI itself (development-exposed),
stage 1 + NER goes from 0.894 to 0.922. The tables above were measured with
0.4.0 and 0.4.1 and are not rerun; this change leaves the stage-1 output on
their corpora as it was, except for two notes. Sources, all labels and
limits:
[results.md](results.md#stage-1-label-rules-on-unseen-corpora-localscrub-042-2026-12-15).

## Reading it

- **Presidio is above bare stage 1 only on the template corpus** (+0.0477
  redaction recall). On MTSamples and MedDeID it is below, with paired
  intervals that exclude zero (-0.0157 [-0.0226, -0.0091] and -0.0463
  [-0.0875, -0.0049]). spaCy gives it person and place names, which stage 1
  intentionally defers to the `[ner]` extra and stage 2 (ADR 0001); stage 1
  makes up the difference with header-field names and clinical identifiers.
  Rules-only localscrub is still not the recommended configuration.
- **With the NER extra, localscrub wins decisively on every corpus**:
  +0.22 to +0.39 redaction recall over Presidio, paired on the same notes.
  The gap is concentrated where a leak hurts:
  - **Clinical identifiers**: Presidio has no MRN or health-plan
    recognizer. It fully redacts 5% of MRNs and 10% of plan IDs on the
    template corpus (1% and 13% on MTSamples), and only where another of its
    patterns happens to overlap. localscrub fully redacts all of them in
    every configuration.
  - **Addresses**: Presidio fully redacted no gold address on the template
    or MTSamples corpus (0.000), and 0.178 on MedDeID. Partial address
    redaction is the canonical re-identification leak.
- **Presidio's strong suit is names on the generated corpora** (0.958 and
  0.987 fully redacted); on MedDeID it fully redacts 0.479 of names.
- **The LLM stage raises recall on every corpus.** Added to NER it gains
  +0.001 on template, +0.004 on MTSamples and +0.058 on MedDeID (0.932 →
  0.990), all with intervals above zero; it never lost a span NER alone
  removed. The NER model and the LLM miss different things (addresses for
  the LLM, names on MedDeID for NER), and neither dominates: NER is ahead
  on the generated corpora, the LLM on MedDeID. The cost is precision
  (0.946 → 0.730 on MedDeID) and about 6 to 7.5 s per note on a GPU.
- **OpenMed 44M in the NER tier ties the default on the generated corpora
  but is 9 points behind on MedDeID** (0.839 vs 0.932): it misses names
  there. Its name precision is higher on all three corpora.
- **The same OpenMed weights remove 38 to 40 points more identifiers
  inside localscrub than through OpenMed's own `deidentify()`.** Most of the
  gap is span form: `deidentify()` masks first and last names and the parts
  of an address separately, so the space or comma between them stays in
  the output (public issue
  [maziyarpanahi/openmed#4152](https://github.com/maziyarpanahi/openmed/issues/4152);
  confirmed here for openmed 4.0.0). It also masks ages, genders, times and
  occupations, which are not Safe Harbor identifiers.
- **Latency**: Presidio is 8 to 13 times faster than stage 1 + NER on the
  CPU (median per note). If its accuracy profile is acceptable for your
  data, that is a real advantage; for clinical text the MRN and address
  rows above say it is not.
- **Cloud APIs**: not yet measured (requires sending the benchmark corpora to
  each provider and an account with each). The qualitative row stands
  regardless of the numbers: the input text crosses your trust boundary —
  see [threat-model.md](threat-model.md).

## Not yet measured

- [ ] Cloud API legs (accuracy, latency, $/note) — postponed; needs provider
      accounts and an explicit decision to send the (synthetic) corpora out.
- [ ] i2b2/n2c2 2014 corpus for literature-comparable numbers (blocked
      upstream, request drafted).
- [ ] The int8 ONNX backend on the 0.4.0 corpora.

## Historical results (before 0.4.0: one seed, no confidence intervals)

The tables below were measured before localscrub 0.4.0: 500 template notes
and 100 MTSamples notes, seed 42, one run per row, no confidence intervals,
`qwen3:14b` as the stage-2 model. The localscrub rows also predate the
detection fixes of 2026-12-04 and, for stage 1 and stage 1 + NER, the
label-anchored names of 2026-12-01. They are kept for the record. Several
conclusions drawn from them do not hold in the 0.4.0 results above:
Presidio is not above bare stage 1 on MTSamples; the LLM does raise
recall over NER; OpenMed 44M matches the default only on the generated
corpora; stage 1 + NER is at 0.995, not 0.999, on MTSamples. The full list
is in [results.md](results.md#what-changed-from-the-earlier-results).

Made with:

```bash
localscrub synth -n 500 --seed 42 -o data/corpora/eval.jsonl
localscrub mtsamples --fetch -n 100 --seed 42 -o data/corpora/mtsamples-100.jsonl

localscrub eval data/corpora/eval.jsonl                # stage 1
localscrub eval data/corpora/eval.jsonl --ner          # + NER extra
localscrub eval data/corpora/eval.jsonl --ner --llm    # full cascade (GPU)

uv run --group bench python scripts/bench_presidio.py data/corpora/eval.jsonl
uv run --group bench python scripts/bench_presidio.py data/corpora/mtsamples-100.jsonl
```

### Template corpus (500 synthetic notes, seed 42)

| system | relaxed F1 | strict F1 | redaction recall | latency/note |
|---|---|---|---|---|
| Presidio (rules-only) | 0.73 | 0.59 | 0.78 | 14 ms (CPU) |
| localscrub stage 1 | 0.79 | 0.74 | 0.66 | µs (CPU) |
| localscrub stage 1 + NER | **0.97** | **0.85** | **0.94** | 184 ms (CPU) |
| localscrub stage 1 + LLM | **0.97** | 0.86 | **0.94** | 8.0 s (GPU) |
| localscrub cascade (NER + LLM) | **0.97** | **0.85** | **0.94** | 17 s (GPU) |

### MTSamples injection benchmark (authentic prose, 100 notes, seed 42)

Precision is a lower bound on this benchmark for every system (the public
transcripts contain their own name- and date-like strings not in the injected
gold) — see [results.md](results.md).

| system | relaxed R | relaxed P† | redaction recall | latency/note |
|---|---|---|---|---|
| Presidio (rules-only) | 0.80 | 0.49 | 0.75 | 46 ms (CPU) |
| localscrub stage 1 | 0.62 | 0.94 | 0.62 | µs (CPU) |
| localscrub stage 1 + NER | **1.00** | 0.81 | **0.999** | 652 ms (CPU) |
| localscrub stage 1 + NER (onnx int8) | **1.00** | 0.89 | **0.999** | ~200 ms (CPU)‡ |
| localscrub stage 1 + OpenMed 44M | **1.00** | **0.93** | **1.000** | ~290 ms (CPU)§ |
| localscrub stage 1 + LLM | 0.99 | 0.82 | 0.967 | 7.2 s (GPU) |
| localscrub cascade (NER + LLM) | **1.00** | 0.76 | **0.999** | 7.4 s (GPU) |

† lower bound.
‡ same model, same per-type table as the torch row (relaxed F1 0.94, strict
F1 0.90 — the 0.89 precision reflects the current NER merge fixes, see
results.md); measured 2026-10-12 on a Core Ultra 9 (AVX-VNNI) laptop against
909 ms for the torch backend in the same session. End-to-end `localscrub
eval` on the 100 notes, model load included: 42 s vs 2 min 04 s; peak RSS
0.75 GB vs 1.6 GB. CPUs without VNNI will see less of the speed-up.
§ torch backend, same session and machine: relaxed F1 0.96, strict F1 0.92,
NAME precision 0.93 (vs 0.81 for `deid_roberta_i2b2`), GEO precision 0.78
(vs 0.88), peak RSS 0.73 GB. The 434M Large sibling scores the same at 6× the
cost. Int8 ONNX of this model drops redaction recall to 0.991 (per-tensor)
or 0.996 (per-channel) for ~90 ms — not worth it for a safety metric, so
`--ner-backend onnx` is only recommended with the default model. Run with
OpenMed's own 55-label de-id instead of inside the cascade, the same model
scores relaxed P 0.62: it also tags ages, genders, section headers and
more, and splits names and addresses into fragments.
