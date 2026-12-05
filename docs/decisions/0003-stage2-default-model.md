# ADR 0003: Stage-2 default model — phi4:14b

- **Status:** accepted
- **Date:** 2026-12-05

## Context

`qwen3:14b` was the stage-2 default from the first stage-2 commit
(2026-07-28). No other model was measured before that choice: it fit a
16 GB GPU, it took a JSON schema, and it was on the machine. ADR 0002 fixed
the interface (verbatim snippets, additive merge), not the model.

Two things made the choice worth a test. In 0.3.0 a prompt change made
`qwen3:14b` drop signature names (fixed in 0.3.1, ADR 0002 amendment
"flagged spans in a second call"). And with 0.3.1 every span that
`qwen3:14b` fails to redact fully on the two benchmark corpora is an
address: it finds each one and returns a part of it.

## Decision

`DEFAULT_MODEL` is `phi4:14b` (Microsoft Phi-4, 14.7B, Q4_K_M, MIT license,
9.1 GB download). The prompt, the schema and every option stay the same.
`--model` still takes any Ollama model; `--model qwen3:14b` gives the old
behavior.

The NER default stays `obi/deid_roberta_i2b2`, and stage 2 stays a separate
tier. A single NER model as the only detector was tested and rejected (see
"What was rejected").

## Measurements

Stage 1 + LLM, no NER, localscrub 0.3.1, Ollama 0.40.17, one RTX 5080 Laptop
GPU (16 GB), every model 100% on the GPU, temperature 0, seed 0, `num_ctx`
8192. One run per cell. Corpora: the first 50 notes of the template corpus
(seed 42), the MTSamples injection benchmark (100 notes) and MedDeID en-US
(150 notes). The full table is in [results.md](../results.md).

| model | redaction recall (template / MTSamples / MedDeID) | names fully redacted | addresses fully redacted | median s/note |
|---|---|---|---|---|
| `qwen3:14b` | 0.940 / 0.961 / 0.899 | 142/142, 235/235, 382/399 | 0/30, 1/28, 15/73 | 4.9 / 3.7 / 3.3 |
| `phi4:14b` | **0.978 / 0.997 / 0.956** | 142/142, 235/235, **396/399** | **19/30, 26/28, 46/73** | 4.8 / 3.5 / 3.1 |
| `gemma4:12b` | 0.946 / 0.981 / 0.942 | 142/142, 235/235, 386/399 | 3/30, 15/28, 42/73 | **3.4 / 2.2 / 1.8** |
| `qwen3:8b` | 0.938 / 0.984 / not run | 141/142, 229/235 | 0/30, 23/28 | 2.4 / 1.8 |
| `qwen3.5:latest` | 0.938 / not run / not run | 136/142 | 5/30 | 4.6 |

With the default NER model in stage 1, on MedDeID (NER alone: 0.932, 360 of
399 names):

| stage 2 | redaction recall | names | addresses | relaxed precision |
|---|---|---|---|---|
| `qwen3:14b` | 0.976 | 386/399 | 71/73 | 0.82 |
| `phi4:14b` | **0.990** | **398/399** | 71/73 | 0.72 |
| `gemma4:12b` | 0.979 | 385/399 | 72/73 | 0.81 |

## Rationale

- **Recall is the safety metric, and `phi4:14b` leads on every corpus**,
  alone and with NER. The gain is mostly whole addresses, and names on
  MedDeID.
- **Same cost.** Time per note and memory are what `qwen3:14b` takes
  (10.6 GB against 10.5 GB loaded).
- **No runaway replies.** `qwen3:14b` ran three replies to the `num_predict`
  limit on MTSamples (the slowest note took 105 s); `phi4:14b` and
  `gemma4:12b` ran none, and no model had a failed note.
- **A smaller model was not enough.** `qwen3:8b` is twice as fast and
  misses 6 of 235 names on MTSamples; `qwen3.5:latest` misses 6 of 142 on
  the templates.

## What was rejected

- **`gemma4:12b` as the default.** It is 30% to 45% faster with the best
  precision, but with NER its recall on MedDeID is that of `qwen3:14b`. It
  is the model to pass to `--model` when speed counts more.
- **One NER model and no LLM tier.** On the template corpus and MTSamples
  the NER models beat every LLM on recall, on CPU (0.997 to 1.000). On
  MedDeID they miss names the LLMs find: the default NER model fully redacts
  360 of 399, OpenMed 44M 286, OpenMed Base 184M 269, OpenMed Large 434M
  284. A larger OpenMed model does not close that gap, at about 4 to 12
  times the run time of the 44M model.

## Consequences

- `phi4:14b` redacts more text that is not an identifier: relaxed precision
  on MedDeID is 0.74 alone (0.83 for `qwen3:14b`) and 0.72 with NER (0.82).
  On the template corpus and MTSamples the two are within 0.02.
- A user with only `qwen3:14b` pulled gets an HTTP 404 error from `--llm`
  until they run `ollama pull phi4:14b` or pass `--model qwen3:14b`.
- `synth --diversify` shares the default, so it now paraphrases with
  `phi4:14b` too. On a 20-note check (seed 42) all 20 rewrites passed the
  span checks (19 of 20 with `qwen3:14b`).
- The stage-2 rows in the older tables of results.md and benchmark.md were
  measured with `qwen3:14b` and say so.
- Limits of this test: one run per cell on 50 to 150 notes, so a difference
  of one to three spans is not a finding; MedDeID is a synthetic corpus;
  the prompt was written against `qwen3:14b`, which favors that model if
  it favors any.
