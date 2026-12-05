# Contributing to localscrub

Thank you for your interest. Bug reports, recognizers, benchmark results and
documentation fixes are all welcome. For questions and response times, see
[SUPPORT.md](SUPPORT.md).

## The one hard rule: no real PHI

Never put real patient data, or any other real personal data, in an issue, a
pull request, a test, a commit message or a log excerpt. This also applies
to text you believe is already de-identified.

- Build examples from made-up values, or generate them:
  `localscrub synth -n 5 --seed 1`.
- Licensed corpora (i2b2/n2c2 and similar) must never enter the repository
  or an issue. `.gitignore` blocks the usual paths, but the rule is yours to
  keep.
- If you see real PHI in the tracker, do not quote it. Follow the private
  channel in [SUPPORT.md](SUPPORT.md#security-issues).

## Reporting a bug

Open a [GitHub issue](https://github.com/valbarov/localscrub/issues) with:

1. the localscrub version (`pip show localscrub`) and Python version;
2. the exact command or Python call, with every flag (`--ner`, `--llm`,
   `--ner-model`, `--ner-backend`);
3. a minimal **synthetic** input that shows the problem;
4. what you expected and what you got (the redacted text, and the
   `--json` report if it helps).

A missed identifier and a false positive are both bugs. For a missed
identifier, please say which tier you expected to catch it: stage 1 does not
detect person names or addresses by design
([ADR 0001](docs/decisions/0001-stage1-engine.md)).

## Proposing a change

For anything larger than a small fix, open an issue first and describe the
plan. This saves you work if the change does not fit the design.

Changes that fit well:

- a new stage-1 recognizer, or a fix to an existing one;
- label maps or fixes for another NER checkpoint (`--ner-model`);
- a new stage-2 backend that implements the `analyzer.Stage2` protocol;
- benchmark results on another public or synthetic corpus, with the script
  that converts it to the eval format;
- documentation and examples.

## Development setup

You need Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/valbarov/localscrub.git
cd localscrub
uv sync --locked                # runtime + dev tools, exactly as in uv.lock
uv run ruff check .             # lint
uv run ruff format --check src tests scripts   # formatting; drop --check to fix
uv run pytest -q                # tests, about 15 s
```

CI runs the same checks on every pull request, on Linux and Windows with
Python 3.12 and 3.13, and also builds the wheel and smoke-tests it. All of
them must pass. If you change dependencies, run `uv lock` and commit
`uv.lock` with the change; `--locked` fails when the two disagree.

The test suite needs no model, no Ollama server and no network: the NER
model and Ollama are replaced by fakes. Two pytest markers select special
tests:

- `perf`: wall-clock bounds on large adversarial input, with a wide margin.
  They run by default; skip them on a slow or busy machine with
  `uv run pytest -q -m "not perf"`.
- `real_model`: loads the real default NER model from the local Hugging Face
  cache. Skipped unless you set `LOCALSCRUB_REAL_MODEL_TESTS=1`, and needs
  `uv sync --extra ner` and the cached model.

To work offline once the environment is set up, add `--offline` to `uv`
(`uv run --offline pytest -q`) so it uses only its cache, and set
`HF_HUB_OFFLINE=1` (or pass `--offline` to `localscrub scrub`) so a missing
NER model is an error instead of a download.

The model tiers are optional. Install them only when you work on them:
`uv sync --extra ner` for the NER tier, `uv sync --extra ner-onnx` for the
ONNX backend, `uv sync --group bench` for the Presidio baseline, and
`uv sync --group train` for the fine-tune recipe. Stage 2 needs a local
[Ollama](https://ollama.com) server.

## Design rules

These rules are what the project promises to its users. A pull request that
breaks one of them needs a new or amended decision record in
[docs/decisions/](docs/decisions/) and will be discussed before review.

- **Fail closed.** An uncertain detection is redacted and escalated, never
  passed through silently.
- **Later stages can add redactions, never remove them.** See
  [ADR 0002](docs/decisions/0002-stage2-llm-interface.md).
- **No input text leaves the machine.** No telemetry, and no network call
  that carries input text, output text or reports. See
  [docs/threat-model.md](docs/threat-model.md).
- **The base install stays pure Python** with Typer as the only runtime
  dependency. Heavy dependencies go into an extra or a dependency group.
- **Confidence values follow the shared scale** documented at the top of
  `src/localscrub/recognizers/base.py`.

## Tests and numbers

- Every recognizer change needs tests for both matches and non-matches. The
  existing `tests/test_recognizers_*.py` files show the table style.
- `tests/test_evaluation.py` holds per-type regression floors. A change that
  drops a structured identifier type below 0.95 relaxed precision or recall
  fails the build. Do not lower a floor to make a change pass.
- If a change moves accuracy or latency, re-run `localscrub eval` and update
  [docs/results.md](docs/results.md). State the corpus, the seed, the number
  of notes and the hardware. Report results that got worse as well as
  results that got better.

## Pull requests

- Branch from `main`. Keep one topic per pull request.
- Start the commit subject with `feat:`, `fix:`, `perf:`, `docs:` or
  `eval:`, as the history does.
- Say in the description what changed, why, and how you tested it.
- Update the documentation and `ROADMAP.md` when behavior or flags change,
  and add a line under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for
  anything a user would notice.

## License

localscrub is licensed under [Apache-2.0](LICENSE). By submitting a
contribution you agree that it is licensed under the same terms, as
section 5 of the license states.
