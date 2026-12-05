# Threat model and trust boundary

What localscrub defends against, what it explicitly does not, and where your
data actually goes. The audience is whoever has to sign off on using this on
real clinical text.

## The claim, precisely

**"Your data never leaves your machine"** means: no byte of the input text,
the redacted output, or any derived report crosses a network boundary you
did not set up yourself. It does **not** mean the output is guaranteed free
of PHI — de-identification here is *review-and-attest*: localscrub reduces
the residual-risk surface and hands a human an auditable work queue;
sign-off stays human (a project non-goal in [ROADMAP.md](../ROADMAP.md)).

## Data flows

```
input text ──> stage 1: in-process Python (regex/dictionaries/checksums)
           ──> [ner] extra: in-process PyTorch/ONNX inference, CPU, local weights
           ──> stage 2 (--llm): HTTP to --ollama-host (default localhost:11434, your Ollama)
           ──> outputs: redacted text, JSON report, JSONL audit log — local files
```

Complete inventory of what in localscrub can reach the network. Only one row
can carry your text, and only when you point it at another machine:

| when | contacts | what is sent | your data? | how to turn it off |
|---|---|---|---|---|
| `pip install localscrub[...]` | PyPI | package downloads | no | install from a local wheelhouse |
| an `--ner` run whose model is **not** in the local Hugging Face cache (once per model and revision) | `huggingface.co` (or `HF_ENDPOINT`) and its file CDN, over HTTPS | a request for the repo's file list, then the config, tokenizer and weight files, all at the pinned commit (`main` for an unpinned custom `--ner-model`); a User-Agent with the huggingface_hub and Python versions (Hub telemetry is off for this download); your Hugging Face token, if you configured one. A one-line notice on stderr says it is happening | no | `--offline` or `HF_HUB_OFFLINE=1`: a missing model is then an error. Pre-fill the cache on a connected machine and copy it in |
| an `--ner` run whose model **is** cached, both backends, including the one-time ONNX export | nothing | nothing: the model loads from its local snapshot folder, with no update check and no metadata call | — | — |
| `--llm`, `synth --diversify` | your Ollama server at `--ollama-host` | every prompt, which holds **the full note text** (synthetic notes for `synth`) | **yes, if the host is not this machine** | keep the default `localhost`; any other host prints a warning (see below) |
| `ollama pull` (manual, not run by localscrub) | the Ollama registry | model downloads | no | pull once, then go offline |
| `localscrub mtsamples --fetch` | `raw.githubusercontent.com` | one GET of a public benchmark CSV (SHA-256 checked) | no | omit `--fetch` and pass `--csv` |

The NER models are pinned to Hub commits: `obi/deid_roberta_i2b2` at
`78f2152eb93ddd817290ce8dbe46f1a6685e09fc` and
`OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1` at
`a2360d3f42526fc660ac3b2b2301e1c2d94eba61`. Any other `--ner-model` is
unpinned unless you pass `--ner-revision <commit>`. Without it, you get
whatever its `main` branch holds at first download, and later runs reuse that
cached copy. The ONNX export is built locally from the cached snapshot. Its
folder name carries the commit, so a changed pin never reuses an old export.

Once the models are cached, nothing above runs except stage 2 against your
own Ollama, so localscrub runs air-gapped. The scripts under `scripts/` (fine-tune and
benchmark tools for maintainers, not installed by `pip`) load base models
with the library defaults and do contact the Hub; they only ever read
synthetic or public data.

If `--ollama-host` is not `localhost` or a loopback address, *you* have
moved the trust boundary. localscrub then prints a warning on stderr
naming the host (and noting when the connection is `http://`, i.e.
unencrypted), but does not block it. The flag exists for LAN GPU boxes;
pointing it at a hosted endpoint re-creates exactly the cloud-API data flow
this project exists to avoid. The roadmap's optional Bedrock adapter, if it
ships, will carry the same warning in bold: it is explicitly **not** local.

## Fail-closed properties (enforced by code, tested in CI)

- **Uncertainty redacts.** A span in the escalation band is redacted under
  its best-guess type *and* flagged for stage-2/human review
  (`redact_escalated` defaults on). Ambiguous overlaps escalate rather than
  silently picking a winner.
- **Models can add, never subtract** ([ADR 0002](decisions/0002-stage2-llm-interface.md)).
  Stage-2 output merges additively: it cannot remove, shrink, or overrule a
  stage-1 detection, and its *silence* about an escalated span never
  unredacts it.
- **Snippets are verified.** Stage 2 returns verbatim substrings, not
  offsets; anything that doesn't literally occur in the document is dropped.
- **No silent truncation.** Ollama cuts a prompt longer than its context
  window without an error. Stage 2 therefore sends a long note in
  overlapping windows sized well inside `num_ctx` (with no tokenizer, from
  a pessimistic 2 characters per token). If the server still reports a
  prompt over the budget or a reply cut at the token limit, the window is
  read again in smaller pieces, and if that fails too, stage 2 raises an
  error instead of passing on a partly read note. A backend that reports
  no token counts relies on the character budget alone.
- **Regression floors.** CI fails if any structured identifier type drops
  below 0.95 precision/recall (`tests/test_evaluation.py`).

## Threats considered

**Missed PHI (the primary risk).** Quantified, not hand-waved: redaction
recall per configuration and corpus is published in
[results.md](results.md) / [benchmark.md](benchmark.md), including what each
tier honestly cannot see (bare stage 1 catches no names or addresses — by
design; use the `[ner]` extra). Candidates below the confidence floor are
dropped *silently* — lower `floor_threshold` if your risk posture demands a
noisier review queue.

**Partial-redaction leaks.** A clipped address ("[GEO_1] Lane, Dayton") can
re-identify. We measure and publish *fully-redacted* rates per type, not
just overlap recall — it is the headline number precisely because partial
credit is worthless here.

**Prompt injection via the note text.** Stage 2 feeds untrusted text to an
LLM, so assume an adversarial document can steer the model completely. The
merge contract caps the blast radius: a fully hijacked model **cannot
unredact anything** — it can only (a) fail to add detections, leaving you
with stage-1 behavior, (b) add spurious spans (over-redaction, a nuisance),
or (c) falsely "confirm" an escalated span, which keeps it redacted but
launders it out of the human-review queue. (c) is the real one: if your
inputs may be adversarial, review escalations *and* stage-2 confirmations.

**Model supply chain.** Both models run locally with no tool access and no
network path, so a malicious model cannot exfiltrate — the exposure is
detection quality, which the eval harness measures against *your* corpus.
The NER weights are pinned to a Hub commit (see the table above), so a
changed or malicious upload to the model repo cannot silently change what
is redacted. A custom `--ner-model` needs `--ner-revision` for the same
guarantee. Ollama models are referenced by tag, not digest; pin them on the
Ollama side if your policy requires it.

**Output-side leaks.** Know what each artifact contains: the redacted text
is the product; the **JSON report contains the original matched text** (it
must, for human review) — treat it with the same controls as the source
document; the **audit log contains offsets, types, and confidences only, no
text** — safe to ship to a SIEM. Placeholders are numbered per type and
carry no content. Error and warning messages (stderr, `RuntimeWarning`s
from `localscrub eval`, `str`/`repr` of `OllamaError`) state only the
failure kind, lengths, positions, status codes, and model name — never note
text, model replies, or Ollama response bodies, which can quote the note.
The raw reply that failed to parse is kept on `OllamaError.reply` for
debugging; it may hold PHI, and localscrub never prints or logs it. Crash
tracebacks do not show local variables. Your own code can still leak:
don't log `ScrubResult`, `Entity`, or `Escalation` objects, whose `repr`
includes the matched text.

**Regression as a threat.** A recognizer "improvement" that silently drops
recall is a privacy incident with a delay. Hence per-type CI floors and the
`--fail-on-detect` exit code for gating pipelines on fixtures that must
stay clean.

## Explicitly out of scope (v1)

- **Certification.** No claim of HIPAA Safe Harbor compliance; localscrub
  produces evidence for *your* expert determination or attestation.
- **Inference and linkage attacks** on what remains: years, rare diagnoses,
  facility patterns. Safe Harbor's residual-risk clause is a human judgment.
- **Obfuscated PHI** (leetspeak, deliberate misspellings) beyond what the
  models generalize to; adversarial *evasion* is not benchmarked yet.
- **Non-text media** (images, audio, DICOM), non-English text.
- **Host compromise.** localscrub inherits the machine's security: memory,
  swap, crash dumps, and shell history are the platform's problem. Run it
  in the same enclave you'd trust with the unredacted text.
- **Training on real PHI** — never done, in any pipeline, including the
  fine-tune recipe (synthetic corpus only).

## Operational checklist

1. Pull models once, then run air-gapped if policy allows; add `--offline`
   so a missing model fails instead of downloading.
2. Use `[ner]` at minimum for free-text clinical notes (see the
   [benchmark](benchmark.md) for why rules-only is not enough).
3. Keep JSON reports under source-document controls; audit logs are the
   shareable artifact.
4. Review the escalation queue; on possibly-adversarial input, review
   stage-2 confirmations too.
5. Re-run `localscrub eval` on a corpus that looks like *your* data before
   trusting any number in ours.
