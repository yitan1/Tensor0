# Contributing to Tensor0

Tensor0 is experimental; discuss substantial API or scope changes in a
[GitHub issue](https://github.com/yitan1/Tensor0/issues) before implementation.
Keep changes focused and include a regression test for bug fixes.

## Review and acceptance

Maintainers may push reviewed, locally tested changes directly to `main`; CI
runs after the push. Feature branches and pull requests are optional for larger
changes or collaboration. No permanent development branch is required. When
using pull requests, keep one per task, not per commit, and separate unrelated
refactoring and formatting. The maintainer may review locally and merge after
CI passes, without a separate GitHub Approve review. Recheck changes made after
local review. Agents must not merge PRs on their own.

Use the PR template to report maintenance cost, verification and changes to
acceptance standards. Human review must approve new dependencies, public APIs,
and changes to tests, numerical tolerances, skips, suppressions or CI rules.
Do not weaken a check just to obtain a green result: provide the requirement or
evidence for changing it. An implementing agent must not approve its own changes.

Reviewers should check scope and acceptance-standard changes first, then inspect
regression tests and the main implementation path. Passing CI does not establish
that an abstraction is necessary or that the code is maintainable.

Static checks cannot establish that dynamic imports or filesystem access
respect package boundaries. Review those separately.

## Development and verification

Follow [local setup](docs/development.md#local-setup),
[verification](docs/development.md#verification) and the
[strict documentation build](docs/development.md#documentation-site).
For packaging changes, use the [installed-artifact checklist](docs/releasing.md);
an editable install is not distribution validation.

For user-facing changes, update examples and `CHANGELOG.md` under `Unreleased`.
Include migration advice for API changes. See the [API inventory](docs/api.md)
and [supported numerical baseline](docs/support.md).

Use English for public documentation and code comments. Include exact test
commands and environment details in the pull request; do not claim unexecuted
platforms or Python versions as verified. There is no required automatic version
bump, tag or publication for a contribution.

For bug reports, include versions, device, dtype and a small reproducer. See the [reporting guidance](docs/support.md#reporting-problems).
