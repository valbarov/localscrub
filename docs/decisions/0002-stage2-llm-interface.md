# ADR 0002: Stage-2 LLM interface — verbatim snippets, additive merge

- **Status:** accepted (amended 2026-08-16: containment supersedes;
  amended 2026-12-04: partial overlap merges; amended 2026-12-04: tolerant
  snippet matching)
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
stage-1 detections win overlaps; escalations the model confirms are resolved;
escalations the model is silent on remain escalated and redacted. Stage 2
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
- One model call per document, whole-document context; long documents will
  need chunking (deferred until an input longer than a model context shows up
  in practice).
- The backend seam is `analyzer.Stage2` (a Protocol) and `llm.OllamaClient`;
  vLLM/Bedrock adapters implement the same `generate` shape later without
  touching the merge.
- Cascade accuracy is measured by `localscrub eval --llm` against the same
  gold corpora as stage 1; numbers live in docs/results.md.
