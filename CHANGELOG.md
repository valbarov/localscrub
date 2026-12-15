# Changelog

All notable changes to localscrub are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [semantic versioning](https://semver.org/) with a pre-1.0 API: a minor
version can change behavior.

## [Unreleased]

## [0.4.2] - 2026-12-15

### Added

- The benchmark harness behind the published numbers, in `scripts/`:
  `bench_spans.py` (prepares the corpora and runs one system over one
  corpus, with one record per gold span and per note), `bench_all.py`
  (resumable driver over every system and corpus, with a GPU check for the
  LLM systems), `bench_ci.py` (note-level cluster bootstrap confidence
  intervals and paired comparisons) and `bench_injection.py` (the
  prompt-injection experiment). Their outputs hold ids, offsets, types and
  counts, never note text. Unit tests in `tests/test_bench_spans.py`,
  `tests/test_bench_ci.py` and `tests/test_bench_injection.py`; the
  bootstrap tests skip without numpy, which comes with the `[ner]` extra.
- `scripts/meddeid_heldout.py` and the id lists in `docs/data/` rebuild the
  held-out MedDeID sample of 2026-12-09 from the public release.
- `localscrub synthhospital` (experimental): a second injection benchmark
  on the public Synthetic Hospital corpus (arXiv:2609.30027, MIT license,
  fully synthetic EHR-style encounter notes). It injects the same synthetic
  identifiers as `localscrub mtsamples`, through the shared
  `corpus.mtsamples.inject` (MTSamples output is unchanged); the header
  date and provider name of each note are exact gold spans as well. The
  data is downloaded at a pinned commit, verified by SHA-256 and never
  redistributed. It is not part of the published benchmark.
- `localscrub asqphi` (experimental): converts the public ASQ-PHI query
  benchmark (doi:10.1016/j.dib.2026.112586, MIT license, fully synthetic)
  to corpus JSONL: 1,051 short clinical search queries, 832 with 2,973
  labeled identifiers and 219 hard negatives with none (note type
  `asqphi-negative`). Nothing is injected: the gold spans are the
  dataset's own labels, located by exact string, and a value that cannot
  be located is an error. The file is downloaded at a pinned commit,
  verified by SHA-256 and never redistributed. It is not part of the
  published benchmark. Its misses were read to find the stage-1 gaps fixed
  below, so from this change on it is development-exposed, not held out.
- `localscrub synth --wide-formats` (`generate_corpus(...,
  wide_formats=True)`): an opt-in template corpus that writes dates, record
  numbers and plan IDs in a wider set of formats (`15th March 2024`, `Mar
  15, '24`, `QR-204418`), draws ID labels from banks (`Med rec #`, `Chart
  number:`, `Insurance ID:`, `Medicare number:`, `MRN: #`), plants
  encounter numbers (`OTHER_UNIQUE_ID`) and adds three note types. The
  formats are written from how such identifiers are formatted, not from
  what the recognizers accept. Without the flag the output for a seed is
  byte-for-byte what it was, and a test pins the digest of the published
  `template-s1` corpus. On this corpus (seeds 1 and 2, 500 notes each)
  stage 1 fully redacted 71% of the dates, 76% of the record numbers, 70%
  of the plan IDs and 5% of the encounter numbers before the fixes below,
  and all of them after.

### Changed

- Documentation: [docs/results.md](docs/results.md) and
  [docs/benchmark.md](docs/benchmark.md) now report the localscrub 0.4.0
  results on 5 seeds × 500 notes per generated corpus plus the MedDeID
  en-US test set, with 95% bootstrap confidence intervals and paired
  comparisons; the prompt-injection experiment on 0.4.1; the merge-contract
  property test; and the exact commands to reproduce them. Earlier claims
  the new data contradicts are corrected: Presidio is above bare stage 1
  only on the template corpus; the OpenMed 44M model matches the default
  NER only on the generated corpora; adding the LLM to NER raises
  redaction recall on all three corpora; and the NER model is ahead of the
  LLM only on the generated corpora. The older single-seed tables are kept
  as history. README and quickstart figures are updated to match.
- Documentation: [docs/results.md](docs/results.md) and
  [docs/benchmark.md](docs/benchmark.md) add a held-out evaluation on 0.4.1:
  500 MedDeID en-US notes from the separate corpus release, never used in
  development, drawn with a fixed seed and frozen before any run, on all
  seven systems with 95% bootstrap intervals. The results match the
  development-exposed test set (full cascade 0.992, NER 0.940, stage 1
  0.590 redaction recall). README and quickstart quote the held-out figures
  next to the exposed ones.

### Fixed

- Stage 1 missed a labeled name that follows a courtesy title with a
  period: `Provider: Dr. Robert Taylor, MD` and `Patient: Mr. John Smith`
  were not detected at all. The labeled-name rule now skips `Dr`, `Mr`,
  `Mrs`, `Ms`, `Mx`, `Miss` and `Prof` (with or without a period) between
  the label and the name. The title is evidence only and stays outside the
  span, so `Patient: Ms Alma Quimby` now redacts `Alma Quimby` and keeps
  `Ms`.
- NER tier: a name that starts a line could lose its first word, or leak
  whole. The transformers pipeline counts a word after a line break as the
  tail of the previous line's last word, so `Alma Yarrow tolerated the
  procedure well.` at a line start came back as `Yarrow`, although the
  model had labeled both words. The existing re-check runs the line on its
  own, where the model has little context and often does not label the
  first word again. Two changes:
  - When the lone line does not label the first word, the recognizer now
    reads the model's per-token labels for the note itself and adds the
    word if its first token carries the span's type. This costs one more
    model call for a window that has such a line. An injected `pipeline`
    has no per-token labels unless `token_labels=` is passed.
  - A first word added by the line re-check no longer lowers the
    confidence of the span the first pass found. Before, a first name the
    lone line scored 0.39 was joined to a 0.99 surname at 0.39, under the
    0.4 floor, and the whole name was dropped.

  Effect on stage 1 + NER redaction recall, old against new code on the
  same notes: no change on MTSamples (2,500 notes) and the MedDeID test set;
  0.9395 → 0.9399 on the held-out MedDeID sample; up by at most 0.0004 on
  each template seed; 0.9915 → 0.9949 on the experimental Synthetic Hospital
  corpus. No span was lost. Spans that keep their text can get a higher
  confidence, so fewer reach the escalation band. The tables in
  docs/results.md were measured with 0.4.0 and 0.4.1 and are not rerun.
- Stage 1 missed labeled identifiers and dates in common written forms.
  The rules now cover the class, not a list of examples:
  - Separator: between an ID label and its value there may be an `is`, a
    number sign, a colon and a number sign before the value (`MRN #: 123`,
    `MRN: #123`, `Account: #123`). Before, one colon or one number sign.
    The number sign stays outside the span.
  - Record numbers: `medical record` and `med rec` with or without an ID
    word; `record`, `chart`, `hospital`, `patient`, `pt` with `number`,
    `no.`, `ID` or `#`; `unit number`; upper-case `MR`, `EMR`, `EHR` with
    an ID word (`MR# 123`).
  - Plan IDs: `insurance`, `insurer`, `ins.`, `health plan`, `health card`,
    `health`, `coverage`, `Medicare`, `Medicaid`, `HMO`/`PPO`/`EPO` with an
    ID word; `MBI` and `HICN` alone; `Insurance: QR-204418` and `insurance
    is QR-204418` (no ID word; the full words `insurance` and `insurer`
    only) escalated at 0.60.
  - New `LabeledIdRecognizer` (`OTHER_UNIQUE_ID`): encounter, visit, case,
    claim, referral, authorization, admission, episode, order, requisition,
    reference and confirmation numbers, `CSN`, `FIN`; a bare `ID:` /
    `ID #` label escalated at 0.60.
  - Dates: day first with an ordinal (`15th March 2024`, `3rd of March
    2024`), and a two-digit year after an apostrophe (`Mar 15, '24`, `15
    Mar '24`, `Mar '24`). Before, `12th April 2022` lost its `12th` and
    `Aug 10, '23` its year.
  - One line: the words of an ID label (record, plan, account, license,
    accession and encounter numbers) are on one line, with only spaces or
    tabs between them. Before, a word that ended a line and a word that
    started the next were read as one label: `Order`, then `Code: E0601`
    was redacted as an order code. The value may still be on the line
    after its label. If the second line starts with `ID:`, the bare `ID`
    rule still takes the value (escalated at 0.60).

  Effect, old against new code on the same notes: stage-1 output is
  identical on every published corpus (template and MTSamples seeds 1-5,
  both MedDeID sets) and on Synthetic Hospital, except two MTSamples
  seed-3 notes, where the transcript's own placeholder `MR#: 0000000` is
  now redacted (two more spans outside the gold; redaction recall
  unchanged). On ASQ-PHI, stage 1 + NER redaction recall goes from 0.894 to
  0.922 with no new span outside the gold and the same 15 of 219 hard
  negatives touched. Of the 233 spans still not fully redacted there, 177
  keep only a title (`Dr.`) or a separator (`#`, `,`) that the dataset
  counts as part of the identifier, 24 only a generic word (`clinic`), 12
  are relative dates (`last week`) or the word `email`, and 2 are plan IDs
  after `ins:` / `ins is`: the short forms `ins.` and `insur.` are a label
  only with an ID word, because `Ins:` also heads an insulin line.

  On three public corpora that no development run had used (150 English
  letters of a multilingual benchmark, 2,225 English medical PII documents,
  125,689 Outis notes), old against new stage 1: redacted record numbers
  and IDs go up on each (for example `MRN` 0.521 → 0.753 and `ID` 0.206 →
  0.411 on Outis train), no gold span is lost, and 40 new spans fall
  outside the gold, 39 of them from the bare `ID` rule. Details:
  [docs/results.md](docs/results.md#stage-1-label-rules-on-unseen-corpora-localscrub-042-2026-12-15).
- Stage 1 took quadratic or cubic time on a labeled-ID label followed by a
  long run of spaces: each optional part of the separator was its own
  `\s*`. With the released 0.4.1, a text with three `MRN` labels, each
  followed by 8,000 spaces, took 9.6 s in `MrnRecognizer`, and three
  `account` labels with 2,000 spaces each took 225 s in
  `AccountNumberRecognizer`. The shared separator reads a run of spaces
  once; both now take milliseconds, and a `perf` test covers every
  labeled-ID recognizer.
- Documentation: README, the quickstart, docs/benchmark.md and
  docs/results.md described the MedDeID en-US test set (150 notes) as held
  out from development. It was not: the recognizer fixes in `a04ef98` and
  `bf7ff1a` and the stage-2 model choice in `9bae861` used it. The docs and
  the `bench_ci.py` group label now say so; the numbers are unchanged.

## [0.4.1] - 2026-12-08

### Added

- Property-based tests of the ADR 0002 stage-2 merge contract in
  `tests/test_merge_contract_property.py`: generated notes, stage-1 results
  and stage-2 output (including a failed or hijacked model) must never
  shrink the redacted set, and an escalation leaves the review queue only
  when it is fully covered. CI runs 200 examples per test;
  `HYPOTHESIS_PROFILE=thorough` runs 10,000. Hypothesis
  (`hypothesis>=6.170.34`) is a new dev dependency.

### Fixed

- **(behavior change)** With `ScrubConfig(redact_escalated=False)`, stage 2
  could take an escalation out of the review queue while part of it was
  still in the output. Before, `apply_stage2` resolved an escalation when
  any stage-2 span overlapped it, even by one character: for the escalation
  `Alma Quimby` and the stage-2 snippet `Quimby`, only `Quimby` was
  redacted, `Alma` stayed visible, and the escalation left
  `result.escalations`, so no reviewer saw it. Now an escalation is
  resolved only if the redacted entities cover every character of it;
  otherwise it stays escalated, unchanged. Redactions and entities are the
  same as before; only `escalations` can differ. The default config
  (`redact_escalated=True`, and the CLI, which has no option to turn it
  off) is not affected: stage 1 redacts every span it escalates, so a
  confirmed escalation was already fully covered. The code now matches
  ADR 0002, which says a confirmed escalation is covered by an entity. The
  new property-based test found it.

## [0.4.0] - 2026-12-05

### Changed

- **(behavior change)** The default model for `--llm` and for
  `synth --diversify` is `phi4:14b` (was `qwen3:14b`). Run
  `ollama pull phi4:14b` once, or pass `--model qwen3:14b` to keep the old
  model; with neither, `--llm` fails with an HTTP 404 error from Ollama.
  Measured with stage 1 + LLM on 2026-12-05, redaction recall goes from
  0.940 to 0.978 on 50 template notes, from 0.961 to 0.997 on the MTSamples
  benchmark and from 0.899 to 0.956 on MedDeID en-US, at the same time per
  note (3 to 5 s on a 16 GB GPU). The gain is mostly addresses that are now
  redacted whole (26 of 28 on MTSamples, 1 of 28 before). The cost:
  `phi4:14b` redacts more text that is not an identifier on MedDeID
  (relaxed precision 0.74, 0.83 before; 0.72 against 0.82 with `--ner`).
  The comparison of five models is in
  [ADR 0003](docs/decisions/0003-stage2-default-model.md) and
  [results.md](docs/results.md).

## [0.3.1] - 2026-12-05

### Fixed

- **(behavior change)** `--llm` without `--ner` missed names in 0.3.0 that
  0.2.1 found, mostly the clinician's signature at the end of a note. The
  cause: since 0.3.0, stage 1 escalates a name in a header field
  (`Patient: ...`), so most notes sent the model a list of flagged spans,
  and with that list in the prompt the model confirmed the flagged name and
  stopped listing other names. Now stage 2 asks first with no flagged spans,
  and asks about flagged spans in a second call only for those the first
  reply did not cover, reading only the windows that hold one. The result
  is the union of both calls. Measured with qwen3:14b: on 50 synthetic
  notes, 142 of 142 names are fully redacted (133 of 142 in 0.3.0), relaxed
  recall is 1.00 (0.98), strict F1 0.913 (0.895) and redaction recall 0.940
  (0.923), with 50 calls for 50 notes, because the first replies covered
  every flagged span. On the MTSamples benchmark (100 notes), redaction
  recall is unchanged at 0.960 and all 235 names are fully redacted (234 in
  0.3.0), with 108 calls in place of 100. The cost there: without the list
  the model returns more spans that are not in the injected gold set (mostly
  dates and names of the original transcripts), so the lower-bound relaxed
  precision falls from 0.82 to 0.75 and strict F1 from 0.82 to 0.78. The
  second call costs one more model call per window that holds an uncovered
  flagged span.
  `LlmExtractor.last_stats` has two new counts, `flagged` and `rechecked`,
  and `calls` counts both calls.
- **(behavior change)** Two stage-2 snippets that overlap only in part are
  redacted as their union, typed by the longer one. Before, the extractor
  dropped the shorter snippet whole, so the characters only it covered
  stayed in the text. A snippet inside a longer one is still dropped.

## [0.3.0] - 2026-12-04

Entries marked **(behavior change)** can change the output, the exit code or
the cost of a run. Read them before you upgrade.

The accuracy tables in [docs/results.md](docs/results.md) and
[docs/benchmark.md](docs/benchmark.md) were measured before these changes. A
rerun is pending.

### Added

- Batch mode: `scrub` takes several files or a folder, with `--out-dir`,
  `--glob` (default `*.txt`), `-r`/`--recursive`, `--reports` and `--audits`.
  Models load once per run, inputs are never overwritten, and a failed file is
  skipped and makes the run exit 1.
- `--version` and `python -m localscrub`. The version comes from the package
  metadata.
- `--encoding` for input that is not UTF-8.
- `--offline` (a missing NER model is an error instead of a download) and
  `--ner-revision <commit>` to pin a custom `--ner-model`.
- Stage-1 formats: partial dates (`March 15`, `March 2024`, `03/2024`),
  `03.15.1950`, `15-Mar-2024`, `2024/03/15`, dotted SSNs, ten bare digits,
  phone extensions, international `+44 ...` numbers, ages such as `92 y.o.`
  and `94-yr-old`, short MRNs, and `Last, First`, single-word and accented
  names in header fields. Ambiguous forms are escalated, not accepted.
- Stage 1 detects a name that fills a header field (`Patient: ...`,
  `Signed by: ...`), at confidence 0.60, so it is redacted and escalated.
- New labeled identifiers in stage 1: accession and specimen numbers
  (`OTHER_UNIQUE_ID`); license, NPI, DEA and clinician ID numbers
  (`LICENSE_NUMBER`); grouped and slashed MRNs and `patient identifier`.
- NER extra: re-checks of line starts and of lines in all caps or lower
  case, and joins address parts split after the house number. These add
  model calls: one MTSamples run went from 152 s to 252 s.
  `NerRecognizer(case_recheck=False)` turns the letter-case pass off.
- [docs/coverage.md](docs/coverage.md): what each tier detects, per entity
  type. A test checks the table against the code.
- The CLI prints how many stage-2 snippets matched nowhere in the text
  (a count, never the text); `LlmExtractor.last_stats` has the numbers.
- `CONTRIBUTING.md`, `SUPPORT.md`, `SECURITY.md` and this changelog. CI runs
  on Linux and Windows with Python 3.12 and 3.13, and a tag `v*` builds the
  release.

### Changed

- **(behavior change)** Exit codes are now documented and consistent:
  0 success, 1 runtime failure (IO, model, Ollama, any failed file in batch
  mode), 2 usage error, 3 `--fail-on-detect` found something. A user error
  (`--threshold` below the floor, input that does not decode, `--out` into a
  missing folder, an `--ollama-host` that is not an http(s) URL) gives one
  line on stderr instead of a traceback.
- **(behavior change)** A leading UTF-8 byte-order mark is dropped from input
  files. For such a file, every offset in the JSON report and the audit log
  is one lower than before.
- **(behavior change)** The default NER model (`obi/deid_roberta_i2b2`) and
  the OpenMed 44M model are pinned to a Hub commit. A cached copy of another
  commit is not used: the first `--ner` run downloads the pinned commit (or
  fails under `--offline`). A cached model loads with no network request.
- **(behavior change)** The ONNX export folder name now includes the model
  commit (`~/.cache/localscrub/onnx/<model>--<commit>-int8`). The first
  `--ner-backend onnx` run after the upgrade exports the model again, which
  takes a few minutes. The old `<model>-int8` folder is no longer used and
  can be deleted.
- **(behavior change)** A value labeled as an SSN (`SSN: 123456789`) is
  accepted in any separator style at 0.95 instead of escalated.
- `--ollama-host` that is not this machine prints a warning: every stage-2
  prompt holds the note text.
- The README no longer says that all 18 Safe Harbor categories are detected.
  Vehicle, device and biometric identifiers, passports, national IDs and
  secrets have no rule or NER coverage.

### Fixed

- **(behavior change)** Partly overlapping spans are redacted as their union.
  Before, the span that lost the overlap was dropped whole, so its extra
  characters stayed in the output (a URL around an email, the tail of a
  stage-2 span).
- **(behavior change)** Stage-2 snippets now match across letter case and
  line breaks, and never inside a word. Before, `Quimby` from the model left
  `QUIMBY` in the text, and `May` matched inside `Maybe`.
- **(behavior change)** Stage 2 reads a note longer than one prompt (about
  6,500 characters with the defaults) in overlapping windows, one call each.
  Before, Ollama could cut a long note without an error, and that part got
  no stage-2 pass. A reply that is still cut fails the run with exit 1.
- The NER extra cuts its input into windows sized in model tokens. Before,
  1,500-character windows of dense text could exceed 512 tokens and the rest
  of the window was dropped without notice.
- A labeled MRN, license, plan, account or accession value longer than the
  old maximum is taken whole. Before, the rest stayed in the output
  (`MRN: 1234567890123456` became `[MRN_1]3456`).
- A URL no longer includes the period that ends the sentence.
- Redaction recall in `localscrub eval` counts only redacted spans. Before,
  a span that was escalated but not redacted was counted as removed.
- Stage 1 runs in linear time on large and dense input. Before, an 80,000
  character run with no `@` took 9 s in the email pattern, and overlap
  resolution and redaction were quadratic in the number of matches.
- NER: a period after a closing initial (`Spencer G.`) stays in the name
  span, and overlapping finds of one identifier are merged.

### Security

- Error and warning text no longer contains model replies or Ollama response
  bodies. Before, a stage-2 parse error printed the first 200 characters of
  the reply, which can quote the note, to stderr and to eval warnings. Crash
  tracebacks no longer show local variables.
- A cached NER model loads with no update check or metadata call to
  huggingface.co, and the pinned commits keep a changed upload to the model
  repository from changing what is redacted.
- In batch mode, the summary line holds counts only and the audit log has
  `"source": null`, because file names can be PHI.

## [0.2.1] - 2026-11-22

Maintenance release with no code changes.

### Fixed

- A commit reference in the M2 testing notes.
- The project version in `uv.lock` matches `pyproject.toml` again.

## [0.2.0] - 2026-10-12

### Added

- `--ner-backend onnx` (`[ner-onnx]` extra): an int8 ONNX export of the NER
  model, about 3x faster on CPU with the same scores.
- `--ner-model` to swap the NER checkpoint, with
  `OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1` as an opt-in alternative.
- The stage-2 prompt asks for narrative identifiers by name: facilities,
  employers, occupations and narrative dates.

### Changed

- A stage-2 span that contains every stage-1 span it overlaps now replaces
  those fragments (ADR 0002 amendment), so the merge redacts more, never
  less.
- `localscrub eval` retries a note once when stage 2 fails, then scores it
  without stage 2 and reports `llm_failures`, instead of ending the run.

### Fixed

- NER: facility and employer labels (`HOSP`, `PATORG`) were dropped; words
  on the next line got a name's high score; `Marcus T.` and `Whitfield`
  stayed two spans.
- Documentation: the default NER model has 355M parameters (RoBERTa-large).

## [0.1.0] - 2026-07-29

First release.

### Added

- Stage 1: rule recognizers for emails, phone and fax numbers, SSNs, credit
  cards (Luhn), IP addresses, URLs, dates, ages over 89, and labeled MRN,
  health-plan and account numbers, with confidence bands. Uncertain spans
  are redacted and escalated.
- `[ner]` extra: the `obi/deid_roberta_i2b2` clinical NER model for names and
  places, on CPU.
- Stage 2 (`--llm`): a local Ollama model extracts verbatim snippets and
  adjudicates escalations, merged additively so it cannot remove a
  redaction (ADR 0002).
- CLI: `scrub` (redacted text, JSON report, `--report-only`,
  `--fail-on-detect`, JSONL audit log), `synth`, `mtsamples`, `sft` and
  `eval`.
- Evaluation harness with per-entity precision, recall and redaction recall,
  and the quickstart, threat model and benchmark docs.

[Unreleased]: https://github.com/valbarov/localscrub/compare/v0.4.2...HEAD
[0.4.2]: https://github.com/valbarov/localscrub/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/valbarov/localscrub/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/valbarov/localscrub/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/valbarov/localscrub/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/valbarov/localscrub/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/valbarov/localscrub/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/valbarov/localscrub/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/valbarov/localscrub/releases/tag/v0.1.0
