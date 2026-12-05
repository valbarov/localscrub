# Security policy

localscrub removes PHI from text on your own machine. A security problem here
is usually a privacy problem: identifiers that stay in the output, or text
that ends up somewhere it should not.

## Supported versions

| Version | Supported |
|---|---|
| latest release on [PyPI](https://pypi.org/project/localscrub/) | yes |
| older releases | no, please upgrade first |

Fixes go into the next release; there are no backports. Changes per release
are in [CHANGELOG.md](CHANGELOG.md).

## How to report

Report in private, not in a public issue:

1. **Preferred:** GitHub private vulnerability reporting. Open the
   repository's [Security tab](https://github.com/valbarov/localscrub/security)
   and choose **Report a vulnerability**.
2. **Alternative:** email the maintainer address listed under `authors` in
   [pyproject.toml](pyproject.toml).

Include the localscrub version, the command or Python call with every flag
(`--ner`, `--ner-model`, `--ner-backend`, `--llm`), and a synthetic
reproduction. **Never send real patient data or other real personal data**,
not even in a private report. If you cannot show the problem without real
data, describe its shape instead (the format, the length, the label before
it).

You will get an acknowledgement. Once the report is confirmed, a fix or a
public note follows, and the report is credited unless you ask otherwise.
The project is maintained by one person on a best-effort basis (see
[SUPPORT.md](SUPPORT.md)), so there is no guaranteed response time.

## What counts as a vulnerability

- **PHI that leaks through a format documented as covered.** An identifier
  in a format that [docs/coverage.md](docs/coverage.md) lists as detected for
  the tier you ran, and that stays in the redacted output in whole or in part.
- **A broken fail-closed contract.** A way to make a later stage (NER or the
  stage-2 model) remove or shrink a redaction, or to make an escalated span
  pass through unredacted ([ADR 0002](docs/decisions/0002-stage2-llm-interface.md)).
- **PHI in logs or errors.** Input text, model replies or file names of a
  batch run in the audit log, in an error or warning message, in a
  traceback, or in the batch summary line. The JSON report holds the matched
  text by design and is not covered by this item; see
  [docs/threat-model.md](docs/threat-model.md).
- **An unexpected network call.** Any network access not listed in the
  egress table of the [threat model](docs/threat-model.md#data-flows), for
  example a request when the NER model is already cached or `--offline` is
  set, or any request that carries input text other than stage 2 to the
  `--ollama-host` you chose.
- **ReDoS and other denial of service.** Input that makes a stage-1
  recognizer or the redaction step take time far out of proportion to its
  length (stage 1 is meant to run in linear time).
- **An input that overwrites another file** in batch mode, or an output
  written outside the output folder.

## What does not count

These are known limits, documented in [docs/coverage.md](docs/coverage.md)
and the [threat model](docs/threat-model.md). Report them as ordinary
issues, with a synthetic example, if you think the documentation is wrong
or a limit should be lifted:

- formats that docs/coverage.md lists as not detected, or types with no
  recognizer in the tier you ran (for example names in prose or addresses
  without `--ner` or `--llm`; vehicle, device and biometric identifiers,
  passports, national IDs and secrets in any tier);
- a missed identifier on a made-up example in a configuration where the
  format is not documented as covered; this is a normal bug report;
- spans dropped below the confidence floor, escalations a stage-2 model
  "confirms" after prompt injection, and other residual risks the threat
  model describes;
- note text sent to an `--ollama-host` that is not this machine (localscrub
  warns about it), and network access by the maintainer scripts under
  `scripts/`, which `pip` does not install;
- problems inside third-party models or servers (Hugging Face checkpoints,
  Ollama); report those to their projects.
