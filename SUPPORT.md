# Support and governance

## Where to ask

| You have | Go to |
|---|---|
| a bug, a missed identifier or a false positive | [GitHub issues](https://github.com/valbarov/localscrub/issues), following [CONTRIBUTING.md](CONTRIBUTING.md#reporting-a-bug) |
| a question about usage or results | [GitHub issues](https://github.com/valbarov/localscrub/issues), with "question:" at the start of the title |
| a feature idea | [GitHub issues](https://github.com/valbarov/localscrub/issues), after a look at [ROADMAP.md](ROADMAP.md) |
| a security problem | the private channel under [Security issues](#security-issues) |

First reads: the [quickstart](docs/quickstart.md), the
[accuracy tables](docs/results.md), the [benchmark](docs/benchmark.md) and
the [threat model](docs/threat-model.md).

**Never include real patient data or other real personal data** in an issue
or a message. Use a synthetic example.

## What to expect

localscrub is maintained by one person on a best-effort basis.

- Issues and pull requests usually get a first answer within one week. There
  is no guaranteed response time and no paid support.
- Reports of a missed identifier in a documented, supported configuration
  are handled first.
- Fixes go into the next release. There are no backports.

## Supported versions

| Version | Supported |
|---|---|
| latest release on [PyPI](https://pypi.org/project/localscrub/) | yes |
| older releases | no, please upgrade first |

The API is pre-1.0 and can change between minor versions. Changes are listed
in [CHANGELOG.md](CHANGELOG.md). Python 3.12 and later are supported.

## What support does not cover

- A statement that your output meets HIPAA Safe Harbor or any other
  standard. localscrub produces evidence for your own review and sign-off;
  see [docs/threat-model.md](docs/threat-model.md).
- Review of your real data.
- Problems inside third-party models or servers (Hugging Face checkpoints,
  Ollama). Report those to their projects; an issue here is still welcome if
  localscrub should handle the case better.

## Security issues

A missed identifier on a made-up example is an ordinary bug: report it in
public with a synthetic input.

Report these **in private**, not in a public issue:

- a way to make a later stage remove or shrink a redaction, which breaks the
  fail-closed contract;
- input text that appears in the audit log, or leaves the machine;
- any issue that you cannot show without real personal data.

Use GitHub private vulnerability reporting (the repository's
[Security tab](https://github.com/valbarov/localscrub/security)), or send the
report by email to the maintainer address listed under `authors` in
[pyproject.toml](pyproject.toml). Include the version, the configuration
and a synthetic reproduction if one is possible. You will get an
acknowledgement, and a fix or a public note will follow once the report is
confirmed. [SECURITY.md](SECURITY.md) lists what counts as a vulnerability.

## Governance

- The maintainer ([@valbarov](https://github.com/valbarov)) makes the final
  decision on design, scope and releases.
- Design decisions that change behavior are written down as decision records
  in [docs/decisions/](docs/decisions/) before or with the change.
- Direction and non-goals are in [ROADMAP.md](ROADMAP.md).
- Releases are tagged in Git by the maintainer. The tag starts the release
  workflow, which builds the package, creates the GitHub release and
  publishes to PyPI.
- Regular contributors may be invited to become co-maintainers.
