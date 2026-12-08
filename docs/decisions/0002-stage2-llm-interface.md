# ADR 0002: Stage-2 LLM interface — verbatim snippets, additive merge

- **Status:** accepted (amended 2026-08-16: containment supersedes;
  amended 2026-12-04: partial overlap merges; amended 2026-12-04: tolerant
  snippet matching; amended 2026-12-04: long notes in windows; amended
  2026-12-05: flagged spans in a second call)
- **Date:** 2026-07-28

## Context

Stage 2 receives what stage 1 could not settle: escalated spans, plus the
categories rules cannot see at all (NAME, GEO_SUBDIVISION, narrative
identifiers). A local LLM must turn a document into typed spans, and its
output must merge with stage-1 results without weakening the fail-closed
guarantees. The candidate interface designs were:

1. **offset extraction** — the model returns `(type, start, end)` directly;
2. **verbatim-snippet extraction** — the model returns `(type, exact substring)`
   and we locate every occurrence by string search;
3. **rewrite** — the model returns the redacted document itself, and spans are
   recovered by diffing.

## Decision

Use verbatim-snippet extraction (`stage2.py`), constrained to a JSON schema
via Ollama's `format` parameter. Merge additively in `analyzer.apply_stage2`:
stage-1 detections win overlaps; an escalation the model confirms is resolved
once the merged entities cover every character of it (since 0.4.1; a partly
covered one stays escalated); escalations the model is silent on remain
escalated and redacted. Stage 2
never removes or shrinks anything stage 1 produced.

**Amendment (2026-08-16) — containment supersedes.** A stage-2 span that
strictly contains every stage-1 entity it overlaps replaces those entities
("retired from the fire department" over NER's bare "department"). The
original rule assumed stage-1 boundaries are the better-calibrated ones,
which is true for structured identifiers but inverted when stage 1 caught
only a fragment of a narrative identifier: keeping the fragment redacts
"department" while leaking "retired from the fire", exactly the partial
leak the pipeline exists to prevent. Strict containment keeps the original
rule's spirit — an identical or partially overlapping stage-1 span still
wins — and the merge still only ever redacts more, never less. The
superseded fragments' placeholder types are lost in favor of the stage-2
type; that is the same typing-quality bound the Consequences section
already accepts.

**Amendment (2026-12-04) — partial overlap merges.** The 2026-08-16 rule
still dropped a stage-2 span that partly overlaps a stage-1 entity
(neither contains the other), so `[PHONE_1] ext 22` kept the " ext 22"
the model flagged: the same partial leak, from the other side. Now such a
span (or one that bridges several stage-1 entities) merges with them into
one entity over the union span. Stage 1 still wins the label: the union
keeps the type, confidence and stage of the best stage-1 entity it
touches. A stage-2 span already covered by stage-1 entities still adds
nothing, and strict containment still supersedes as above. Every
character any stage-2 span covers is now redacted, and the merge still
only ever redacts more, never less. Stage 1 follows the same rule for its
own overlapping candidates (`Analyzer.analyze`): a lower-ranked candidate
loses the label but not the characters it covers, as long as it would be
redacted on its own.

**Amendment (2026-12-04) — tolerant snippet matching.** Exact substring
search left `QUIMBY, ALMA` in the output when the model returned "Quimby",
dropped "123 Elm Street Springfield" when the note had a line break there,
and matched "May" inside "Maybe". A snippet now matches case-insensitively
(full Unicode case folding, offsets mapped back to the original text), with
any whitespace run matching any whitespace run (newline, CRLF, tab, NBSP).
A match may not start or end inside a word: a letter may not touch a
letter, a digit may not touch a digit ("1234" still matches in "MRN1234").
Two guards keep case folding from redacting common words: a snippet under
3 characters matches case-sensitively ("Al" does not hit "AL" or "et al"),
and a snippet that starts with a capital needs a capital at the match
("May" does not hit the verb "may"; "MAY" still matches). Punctuation at
the snippet's ends is optional: the snippet is searched as given and with
it trimmed. Every exact whole-word match of the old rule still matches.
A snippet that occurs nowhere, or a malformed item, is still dropped, but
now counted on `LlmExtractor.last_stats` (counts only, no text) and shown
by `localscrub scrub --llm` on stderr. Matching only decides which extra
spans stage 2 adds, so the merge still never redacts less.

**Amendment (2026-12-04) — long notes in windows.** The whole note went
into one prompt, and nothing compared its length with `num_ctx`. Ollama
does not reject a prompt longer than `num_ctx`: it cuts it to fit and
only logs "truncating input prompt" on the server. As far as we know from
the runner source (not tested against a server), it keeps the first
`num_keep` tokens and the end of the prompt, so the part dropped is the
instructions and the start of the note. The response has no field that
says so, only a `prompt_eval_count` near `num_ctx` (lower when a prompt
cache is reused). The fix below does not depend on which part is dropped
or on that count. A reply that reaches `num_predict` ends
with `done_reason: "length"`, and the salvage parser then used the part
before the cut. Either way some of the note got no stage-2 pass and the
user was not told. Now `LlmExtractor` plans windows from a character
budget, since no tokenizer for the served model is available offline:
`tokens = num_ctx - num_predict - 64 - ceil(prompt overhead / chars_per_token)`,
`chars = floor(tokens * chars_per_token)`, with `chars_per_token = 2.0` by
default (pessimistic: English clinical prose is near 4) and the full
`num_predict` kept as the reply reserve, so a prompt that fits never makes
Ollama cut or shift the context. With the defaults a window holds 6,492
characters, less each flagged span's prompt line (about 60 characters); a
note that fits is one call with exactly the old prompt, so results on such
notes do not change (the 2026-12-05 amendment below moves the flagged
spans to a second call). A longer note is cut at paragraph, line or word
boundaries, never inside a flagged span, with windows overlapping by up to
400 characters so an identifier at a cut is seen whole in one window. A
flagged span goes to each window that holds it whole, with offsets relative
to that window. Every snippet from every window is searched in the whole
note, as one call's snippets were, so a name found in one window is also
redacted in the others. `OllamaClient.generate` still returns a `str` and
now keeps the server's `done_reason`, `prompt_eval_count` and `eval_count`
on `last_info`. When a window's reply stopped at the token limit, or its
prompt took more tokens than `num_ctx - num_predict`, the window is read
again in smaller windows, at most `max_splits` (2) times; after that,
`extract` raises `OllamaError` with only numbers in the message. The
cascade is fail-closed, so a visible failure is right and a silent partial
pass is not: the CLI exits 1, and `localscrub eval` retries the note, then
scores it without stage 2 and counts the failure. A backend that reports
nothing (a test fake, `scripts/eval_lora.py`) relies on the character
budget alone and keeps the salvage parser. Cost: N windows are N model
calls; `last_stats` counts windows and calls, and `localscrub scrub --llm`
prints one stderr line when a note took more than one window. Every note in
the published corpora is under 3,800 characters, so one window each.

**Amendment (2026-12-05) — flagged spans in a second call.** Stage 1's
escalations went into the one stage-2 prompt, in a block that asks the
model to include each flagged span that is an identifier. Since a stage-1
change of 2026-12-01, a name in a header field (`Patient: Jane Roe`) is
found at low confidence and escalated, so most notes carry such a block.
With the block in the prompt, qwen3:14b (temperature 0) confirmed the
flagged name and stopped listing other names, mostly the clinician's
signature at the end of the note. On 50 synthetic notes, 142 of 142 gold
names were fully redacted with the prompt without the block, and 133 of 142
with it. Rewording the block or moving it inside the prompt did not fix it
(137, 138 and 122 of 142 in four variants). Now `LlmExtractor.extract`
reads the note first with no flagged spans in the prompt, in the windows
above; for a note that fits one prompt that is `extraction_prompt(text)`.
A flagged span counts as covered here when a span located from that first
reply overlaps it. (Since 0.4.1, `apply_stage2` resolves an escalation only
when the merged entities cover all of it, so a flagged span this pass
touches only in part is not asked about again but stays escalated.) Only if
some flagged spans are left uncovered, a second pass lists just those, in
the same prompt as before (`extraction_prompt(window, hints)`, offsets
relative to the window, hint lines counted in the budget, no cut inside a
flagged span), and reads only the windows that hold one; for a short note
that is one more call with the whole note. A window that does not fit is
split as above in either pass. The result is the union of both passes,
through the same snippet search. Where two located snippets overlap, the
one inside the other is dropped as before; two that overlap only in part
now merge into their union, typed by the longer one (before, the shorter
was dropped whole, with the characters only it covered), so the second
pass cannot take a character away from the first. Measured with this
implementation on the same 50 notes: 142 of 142 names, relaxed recall 1.00,
strict F1 0.913 (0.895 before), and 50 calls for 50 notes, because the
first replies covered all 61 flagged spans. On the MTSamples benchmark (100
notes) redaction recall stayed at 0.960, all 235 names were fully redacted
(234 before), and 4 notes needed a second call for 5 of 155 flagged spans
(108 calls in place of 100); without the block the model returned more
spans outside the injected gold set, so the lower-bound relaxed precision
fell from 0.82 to 0.75. Cost: one extra call per
window that holds a flagged span the first reply did not cover, and none
otherwise; `last_stats` counts the flagged spans (`flagged`) and those
asked again (`rechecked`), and `calls` counts both passes. What stays
true: the second pass can only add spans, so stage 2 is still additive;
a failed call in either pass is an `OllamaError` (fail-closed); and an
escalation that neither pass covers stays escalated and redacted, since
silence never unredacts anything.

## Rationale

- **LLMs copy; they don't count.** Character offsets from a language model
  are unreliable, and one bad offset corrupts a redaction. Exact substrings
  are natural for a transformer to produce and cheap to verify — a snippet
  either occurs in the document or the item is dropped.
- **Coreference for free.** Locating every occurrence of a returned snippet
  redacts repeated mentions from a single answer, matching how the numbered
  placeholders already preserve coreference.
- **Silence must not unredact.** A local model's failure to mention a flagged
  span is weak evidence of cleanliness; the roadmap's non-goal ("residual-risk
  sign-off stays human") requires that unconfirmed escalations survive to the
  report. Confirmation, by contrast, upgrades the queue: the span is covered
  by an entity and leaves the human's pile.
- **Rewrite diffing was rejected** because a paraphrasing model can silently
  alter non-PHI clinical content, and span recovery from a diff is exactly the
  offset-fragility problem again.

## Consequences

- When stage 1's best-guess type disagrees with a stage-2 confirmation, the
  stage-1 entity (and its placeholder type) wins; typing quality on those
  spans is bounded by stage-1 calibration until a smarter reconciliation is
  worth its complexity.
- One model call per document that fits one prompt; a longer document is
  read in overlapping windows, one call each, and each window has only its
  own text as context (amendment "long notes in windows"; chunking was
  first deferred until an input longer than a model context showed up).
  A flagged span the first reply did not cover costs one more call for
  each window that holds it (amendment "flagged spans in a second call").
- The backend seam is `analyzer.Stage2` (a Protocol) and `llm.OllamaClient`;
  vLLM/Bedrock adapters implement the same `generate` shape later without
  touching the merge.
- Cascade accuracy is measured by `localscrub eval --llm` against the same
  gold corpora as stage 1; numbers live in docs/results.md.
