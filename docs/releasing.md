# Release and artifact acceptance

## Current release: 0.4.2

**0.4.2 was published on 2026-12-17 UTC**:
[Core on PyPI](https://pypi.org/project/tensor0/0.4.2/) ·
[CUDA companion on PyPI](https://pypi.org/project/tensor0-cuda12/0.4.2/) ·
[GitHub Release v0.4.2](https://github.com/yitan1/Tensor0/releases/tag/v0.4.2).
The immutable tag identifies commit `daf6b93f356f98de878481551b752f9ccd316c98`.

- [CI](https://github.com/yitan1/Tensor0/actions/runs/49996944148) and
  [CPU artifacts](https://github.com/yitan1/Tensor0/actions/runs/49996944591)
  passed on Linux x86_64 and macOS 15 ARM64 across CPython 3.12–3.15.
  The Linux 3.12 installed-wheel suite recorded 7,772 passes and 924 skips,
  excluding the standalone C++ contracts covered separately in CI.
- [CUDA build](https://github.com/yitan1/Tensor0/actions/runs/50005287554)
  passed all four ABI checks. The A100 host verified the CPU baseline before
  adding the companion without replacing the core. GPU acceptance passed
  850 primitive tests (10 CPU-only skips), 18 boundary and 72 TensorMap tests.
- [Publication](https://github.com/yitan1/Tensor0/actions/runs/50007243146)
  used the original artifacts. All eleven PyPI hashes matched, and a fresh
  Linux CPython 3.12 installation passed the CPU smoke check.

## Historical 0.4.1 release

**0.4.1 was published on 2026-12-17 UTC**:
[Core on PyPI](https://pypi.org/project/tensor0/0.4.1/) ·
[CUDA companion on PyPI](https://pypi.org/project/tensor0-cuda12/0.4.1/) ·
[GitHub Release v0.4.1](https://github.com/yitan1/Tensor0/releases/tag/v0.4.1).
The immutable tag identifies commit `2b6c3b87c39c564df04780d79ad9d53e20f84b6a`.

- [CI](https://github.com/yitan1/Tensor0/actions/runs/49795799656) and
  [CPU artifacts](https://github.com/yitan1/Tensor0/actions/runs/49801394697)
  passed for ordinary CPython 3.12–3.15 on Linux x86_64 and macOS 15 ARM64.
- [CUDA build](https://github.com/yitan1/Tensor0/actions/runs/49946920183)
  passed all four ABI checks. The installed Linux CPython 3.12 core passed
  7,643 tests with 924 skips. Adding the companion left the core unchanged.
  On an A100, 850 primitive tests passed (10 CPU-only skips), along with
  18 boundary tests and 72 TensorMap tests.
- [Publication](https://github.com/yitan1/Tensor0/actions/runs/49960661040)
  reused the verified artifacts. All eleven PyPI hashes matched. The Linux
  CPython 3.12 core and companion downloads matched the accepted bytes.

## Historical 0.4.0 release

**0.4.0 was published on 2026-12-16 UTC**:
[Core on PyPI](https://pypi.org/project/tensor0/0.4.0/) ·
[CUDA companion on PyPI](https://pypi.org/project/tensor0-cuda12/0.4.0/) ·
[GitHub Release v0.4.0](https://github.com/yitan1/Tensor0/releases/tag/v0.4.0).
The immutable tag identifies commit `7b915ad1fe472e69199f366f342deff4ea5ffd8d`.
The CUDA initialization ABI changed; upgrade both packages together.

- [CI](https://github.com/yitan1/Tensor0/actions/runs/49694402862) and
  [CPU artifacts](https://github.com/yitan1/Tensor0/actions/runs/49694416364)
  passed for ordinary CPython 3.12–3.15 on Linux x86_64 and macOS 15 ARM64.
- [CUDA build](https://github.com/yitan1/Tensor0/actions/runs/49702580559)
  passed all four ABI checks. The installed Linux CPython 3.12 core passed
  7,642 tests with 924 skips before adding the companion. The unchanged core
  and companion passed 850 primitive tests (10 allowed CPU-only skips),
  18 boundary tests and 72 TensorMap tests on an A100.
- [Publication](https://github.com/yitan1/Tensor0/actions/runs/49709205223)
  used the original artifacts without rebuilding. All eleven files downloaded
  from PyPI matched the accepted bytes. A fresh CPython 3.12 CPU installation
  passed dependency and operation smoke checks.

## Historical 0.3.0 release

**0.3.0 was published on 2026-10-14 UTC**:
[Core on PyPI](https://pypi.org/project/tensor0/0.3.0/) ·
[CUDA companion on PyPI](https://pypi.org/project/tensor0-cuda12/0.3.0/) ·
[GitHub Release v0.3.0](https://github.com/yitan1/Tensor0/releases/tag/v0.3.0).
All eleven original accepted distributions were published without rebuild:
eight core wheels, one shared core sdist, one repaired Linux addon wheel and one
addon sdist. Downloaded PyPI bytes and distribution metadata were verified
against the accepted artifacts.

The validated wheel matrix is ordinary CPython **3.12–3.15**, Linux **x86_64**
(manylinux_2_28, **glibc >=2.28**) and macOS **15+ ARM64 CPU**, requiring Python
**>=3.12** and exact JAX/JAXLIB **0.11.2**. Free-threaded Python is unsupported.
Completed same-source gates:

- [CPU artifacts run 38489243794](https://github.com/yitan1/Tensor0/actions/runs/38489243794):
  all eight wheel jobs passed, including hosted macOS 15.
- [CI run 38489243881](https://github.com/yitan1/Tensor0/actions/runs/38489243881):
  passed.
- [CUDA run 38494504235](https://github.com/yitan1/Tensor0/actions/runs/38494504235):
  all four ABI jobs passed.
- Production A100 exact-pair acceptance: CPU **7,318 passed, 865 skipped**;
  GPU primitives **790 passed, 10 allowed CPU-only skips**, plus **18 boundary**
  and **72 TensorMap** tests. Accepted core bytes remained unchanged after addon
  installation. CUDA's bounded experimental scope is unchanged.
- [Publication run 38497815093](https://github.com/yitan1/Tensor0/actions/runs/38497815093):
  passed; both projects' PyPI files match accepted bytes. A fresh PyPI installation
  smoke check also passed.

The immutable `v0.3.0` tag identifies source commit
`974153a7ba26d11d5f6f51d3f8d5d01abecc0f30`. Its candidate-era documentation
still says `Unreleased`; post-publication documentation on `main` records the
completed release. Do not move the tag or rebuild the published artifacts to
update documentation.

## Historical 0.2.0 release

**0.2.0 was published on 2026-10-12**:
[Core on PyPI](https://pypi.org/project/tensor0/0.2.0/) ·
[CUDA companion on PyPI](https://pypi.org/project/tensor0-cuda12/0.2.0/) ·
[GitHub Release v0.2.0](https://github.com/yitan1/Tensor0/releases/tag/v0.2.0).
All eleven published distributions have hashes matching the original accepted
artifacts: eight core wheels and one core sdist, plus one repaired Linux addon
wheel and one addon sdist. The tested CPU wheel matrix is CPython **3.11–3.14**
on Linux **x86_64**, manylinux_2_28 (**glibc >=2.28**), and macOS **15+ ARM64**.
The experimental CUDA pair passed bounded A100 (`sm_80`) acceptance before
publication. The immutable `v0.2.0` tag identifies source commit
`d679afe1b5930b57dd199f9107e7036796da672c`, not later maintenance changes on `main`.
Historical 0.1.0 artifacts and its tag remain unchanged; never move a release tag.

The following checklist is for **future releases**, not a historical audit.
Each release needs its own acceptance evidence and explicit maintainer approval.
Do not tag or publish merely to exercise packaging.

## Checklist baseline for future releases

The checklist below uses the current exact JAX/JAXLIB **0.11.2** runtime,
Python **>=3.12**, ordinary CPython **3.12–3.15**, daily Linux endpoints
**3.12/3.15**, and all eight Linux/macOS release wheels. Free-threaded Python
is unsupported. Completed 0.4.2 gates do not validate later artifacts; future
releases require fresh evidence while CUDA retains its experimental scope.

## Candidate preparation

- [ ] Select and record a clean source commit, intended distribution version,
  and CPU-only or explicitly experimental CUDA scope. For an intentional
  release, coordinate Python, Cargo and citation metadata rather than inferring
  a release number from `Unreleased`.
- [ ] Review public API changes, migration notes and known limitations in
  [CHANGELOG.md](https://github.com/yitan1/Tensor0/blob/main/CHANGELOG.md).
  Keep the new release entry marked as a candidate until publication is confirmed.
- [ ] Verify dependency pins and vendored XLA FFI headers agree with JAX/JAXLIB
  0.11.2, and check licenses/notices and package metadata.
- [ ] Run the [development verification](development.md#verification) and strict
  [documentation build](development.md#documentation-site). Record exact
  commands, toolchain/runtime versions, outcomes and skips. Do not claim a
  hosted Python matrix unless those jobs actually executed successfully.

## Build and inspect distributions

The [artifact workflow](https://github.com/yitan1/Tensor0/blob/main/.github/workflows/artifacts.yml)
is an artifact-only validation route, not PyPI publishing. The current **0.4.2**
wheel matrix is ordinary CPython **3.12–3.15** on both Linux x86_64 CPU
(manylinux_2_28, glibc >=2.28) and macOS **15+ ARM64 CPU**
(`macosx_15_0_arm64`, not universal2); free-threaded builds are excluded.
Hosted macOS 15 acceptance passed for **0.4.2**, separately from historical
0.2.0.
Verify this matrix anew for each release. Wheels must be built from the extracted
sdist, inspected and tested in isolated installed environments. Consult the
actual workflow configuration, run logs and artifacts: a target matrix is not
an assertion that hosted jobs have passed. Smoke checks do not replace the full
CPU suite or validate CUDA, other architectures or untested Python wheel ABIs.

Candidate preparation is manual on `main`. The target workflow assembles one sdist,
eight interpreter/platform-specific wheels and `SHA256SUMS` into
`tensor0-dist-<sha>`, where `<sha>` is the full candidate commit hash. It does
not create tags or publish.

The Linux job builds the single shared core sdist once. All eight wheel jobs
consume those exact source bytes; the four macOS jobs extract outside the checkout
and use a fresh native target with no cache, `/usr/bin/clang++`, a 15.0 deployment
target and one Cargo build slot. Native ARM64 Python/Rust, macOS 15, matching
FFI headers, Mach-O architecture, wheel metadata, installed origin, wheel and
native payload hashes, native CPU availability and pinned runtime are checked.
All eight ABIs run public smoke/examples against the original non-editable
wheel, with pinned native CPU FFI availability, installed origin, wheel hash and
native payload equality checked. On each platform, Python 3.12 and 3.15 run the
full installed-wheel Python suite (excluding only the standalone C++ contract
file). Python 3.13 and 3.14 run bounded existing copy, update, reduction, dot and
accumulation JIT/AD contracts instead; their wheel jobs remain mandatory.
macOS Rust core and standalone C++ contracts run once on 3.12. Linux Rust
workspace and standalone C++ contracts run once in required same-commit CI.

Linux 3.12 and 3.15 upload `linux-pytest.xml` separately as
`tensor0-linux-tests-<python>-<sha>`. The suite name records the source SHA,
CPU workflow run ID and tested wheel SHA-256. Publication requires the 3.12
report from that exact producer run, matching the Linux wheel used for GPU
acceptance. The verifier rejects errors, failures, duplicate IDs, missing core
test groups and fewer than 7,000 passing cases (excluding skips and subtests).
The verified XML and its digest are retained with the release evidence, never
in a distribution. Older candidates without this report cannot use this workflow.

No CUDA extra is installed on macOS. Serial compilation can still exceed hosted
runner memory; configuration alone is not a successful run.

For code/test/build changes or manual CI dispatch, daily Linux CI runs full
Python tests on 3.12 and 3.15, retaining all build-check files on both interpreters:
these include Python-driven packaging and metadata checks, not just
platform-independent compiler checks. Rust/C++ contracts run
only on the baseline interpreter; blocking Pyright uses Python 3.12.
macOS remains a manual/release gate, not an additional daily build matrix.
No numerical cases or tolerances are removed or relaxed. Documentation-only
pushes and PRs use a light CI classification/result gate and strict documentation
check without native builds or Pyright; their skipped CPU jobs do not count as
release evidence. For a documentation-only candidate SHA, manually dispatch
**CI** on `main` to obtain full same-commit CPU/typing verification. The publisher
accepts a successful full push or manual CI run from the same repository on
`main`, and still requires both original CPU endpoint jobs and blocking Pyright
to be individually successful. A newer light green run cannot hide another
eligible full run at the same SHA. See
[Daily CI triggers and required checks](development.md#daily-ci-triggers-and-required-checks).

The target intermediate-ABI contracts (3.13/3.14) select these existing pytest functions (all
parameters are retained):

- `tests/stride/jax/ad/test_copy.py::test_broadcast_map_transpose_accumulates_and_supports_nested_ad`
- `tests/stride/jax/ad/test_update.py::test_update_jvp_vjp_and_linear_transpose`
- `tests/stride/jax/ad/test_reduction.py::test_mixed_reduction_forward_coefficient_ad_batch_and_nested_transpose`
- `tests/stride/jax/ad/test_dot.py::test_vmap_symbolic_zero_and_native_lowering`
- `tests/stride/jax/ad/test_accumulation.py::test_compact_vmap_and_float32_derivatives_use_native`

These cover signed/broadcast copy and nested transpose, float32/complex64 update,
half/bfloat16/float32/float64/complex reduction, real/mixed-complex dot and native
float32 accumulation, including JIT, batching and forward/reverse AD. They are
compatibility probes, not substitutes for endpoint numerical coverage.
Changes to these gates apply only to future source commits; existing fixed-SHA
runs must be assessed using their own workflows and verification scripts.

The custom archive check only covers Tensor0-specific contents: native build
inputs, Python/type files, declared license files and excluded private/build
paths. It reads version and license patterns from `pyproject.toml` and checks the fixed
release ABI/platform tags against wheel metadata. Maturin generates metadata and wheel
tags, auditwheel checks binary compatibility, and isolated installation plus
`uv pip check` verifies dependency consistency. License-file presence is not a
legal compliance review; metadata still needs maintainer review before release.

Use maturin **1.15.0** for validation (source minimum **>=1.15.0,<2**),
PyO3/Rust `numpy` **0.29**, and freshly rebuilt binaries against the 0.11.2
headers. In a clean candidate checkout with the existing build tools available:

```bash
CARGO_BUILD_JOBS=1 maturin build --release --out dist
maturin sdist --out dist
```

Use an empty candidate output directory, not a mixture of old artifacts. Memory
limits still apply; see [Installation](installation.md). These commands produce
local artifacts, not uploads. Platform/interpreter tags describe the build;
they do not themselves establish portability or manylinux compliance.

- [ ] Inspect wheel and sdist contents: Python package, compiled extension in
  the wheel, native C++ sources/headers and required build inputs in the sdist,
  license files and correct metadata. Check that private files, caches and
  local benchmark outputs are absent.
- [ ] Record artifact filenames and SHA-256 hashes, source commit, Python,
  Rust/C++ toolchains, OS/architecture and build settings.
- [ ] Rebuild a wheel **from the unpacked sdist**, in isolation from the original
  checkout, to prove the source archive is sufficient. Do not reuse the original
  checkout's extension or Cargo build outputs as acceptance evidence.

## Accept the installed artifacts

Test both the checkout-built wheel and the sdist-rebuilt wheel in **separate,
fresh non-editable virtual environments**, with pinned runtime dependencies.
For example, replace the placeholder with one exact candidate filename:

```bash
python3.12 -m venv /tmp/tensor0-candidate
/tmp/tensor0-candidate/bin/python -m pip install /absolute/path/to/candidate.whl
/tmp/tensor0-candidate/bin/python -m pip check
```

- [ ] Run outside the checkout with no source-tree `PYTHONPATH`. Inspect
  `tensor0.__file__` and `tensor0._native.__file__` to confirm both resolve into
  that environment, and check the installed distribution version.
- [ ] Run the [installed CPU smoke check](installation.md#check-the-installed-package)
  using the candidate environment's interpreter. Import alone is insufficient:
  compile and synchronize a native numerical operation.
- [ ] Execute both public example scripts using that interpreter and explicitly
  CPU placement (`JAX_PLATFORMS=cpu`). They may be copied into a neutral working
  directory; do not substitute `uv run`, which could select the checkout's
  development environment.
- [ ] Run the applicable Python suite against the installed package, with test
  tooling provisioned separately. Verify import origins again, including in
  subprocess tests. Retain the complete checkout for source-dependent tests;
  those checks supplement, rather than replace, installed numerical acceptance.
- [ ] Verify every candidate target interpreter, CPython **3.12, 3.13, 3.14 and
  3.15**, with recorded build and installed CPU results. Until the matrix passes,
  describe it as a target, not verified coverage. Package metadata or a pass on
  one interpreter is not evidence for another.
- [ ] If an experimental CUDA artifact is proposed, require
  [manual installed-wheel GPU acceptance](cuda.md#manual-installed-wheel-acceptance)
  of the exact candidate bytes and matching clean source commit, plus recorded
  CPU/no-GPU checks of that wheel. Retain build provenance, hashes, reports,
  driver/device/architecture and skips. Source-native contracts supplement but
  do not replace wheel tests. A CPU pass does not establish CUDA support; do not
  generalize beyond the documented [CUDA matrix](cuda.md).

The separate `cuda-build.yml` workflow checks the companion alone on relevant
pushes to `main` and tests a core/addon pair on path-filtered PRs. Neither
route produces a release candidate. For a final candidate, manually run
it on `main` with the successful CPU `candidate_run_id` from `artifacts.yml` at
exactly the same commit. The workflow verifies the producer's repository,
workflow ID/path, manual event, main branch, completed success and source SHA,
then downloads `tensor0-dist-<sha>` and validates its exact nine-file distribution
set plus `SHA256SUMS` against the current source version. **No core rebuild**
occurs in this mode; `artifacts.yml` remains the sole final CPU producer.

The addon is built once from its independent sdist on the pinned manylinux_2_28
baseline with verified CUDA components. Its raw `py3-none-linux_x86_64` wheel
must undergo genuine `auditwheel repair --plat manylinux_2_28_x86_64 --only-plat`
without exclusions. Only the repaired addon is a candidate; no NVIDIA libraries
may be bundled. The fixed local forwarder eliminates CUDA `DT_NEEDED`, not by
binary patching or blind retagging. Configured repair is not actual compliance
evidence. The resulting `tensor0-cuda-build-<sha>` contains eight unchanged core
wheels, core sdist, addon wheel, addon sdist, `build-info.json` and `SHA256SUMS`.
The manifest covers all eleven distributions. Provenance binds the CPU producer
run ID/URL, commit, exact **Linux** CPython 3.12 pair hashes and both sdist hashes.

Require successful CPython 3.12–3.15 installed checks with each **Linux** CPU wheel and the
**same** addon: CPU smoke before adding the addon with `--no-deps`, actionable
missing-runtime failure, then runtime-only registration/statistics and unchanged
core native hash. No GPU kernels execute and no packages publish in this route.
Artifacts uploaded by the build job are not accepted until all ABI jobs succeed.
Retain those run results and exact-pair GPU evidence separately. Duplicate core
files in the CUDA artifact are acceptance conveniences, not a second publishing
input; publish the original verified CPU bytes only once.

The published 0.4.2 distributions use precise pairing pins; Cargo also uses
version `0.4.2`. Historical 0.2.0 uses its own exact pairing pins. Historical CPU
0.1.0 and its immutable artifacts remain untouched.
The extra selects the addon and GPU JAX automatically. For future candidates,
version selection alone is not publication approval, and earlier combined-wheel
CPU/A100 acceptance does not validate a new pair.
Require independent out-of-tree sdist builds, actual run evidence, then
[exact-pair acceptance](cuda.md#manual-installed-wheel-acceptance): install the
core for the local CPU baseline first, add only addon/dependencies to the SAME environment,
and verify unchanged core bytes before GPU tests. Both installed direct URLs,
wheel hashes and clean source provenance are mandatory. No GPU runner or remote
driver modification is required by this implementation phase.

The `publish.yml` path stages **both distributions** from these exact
candidates, without rebuild or repair. `release_candidate=true` identifies a
manual candidate only: publication also requires completed successful runs and
all four ABI jobs, plus separate production CPU/GPU acceptance. Implementing
this path does not authorize a commit, push, dispatch or publication. For each
future release, fresh final-version artifacts and all acceptance evidence are
required. Earlier development-version artifacts do not validate a final release pair.

## CUDA distribution licensing

Tensor0's own code remains MIT. The dynamic CUDA prototype ships an optional
companion with 11 fixed, SDK-typed local CUDA forwarders to external
`libcudart.so.12`, not an embedded static runtime. It has no CUDA `DT_NEEDED`.
Neither cudart nor the NVIDIA driver may be bundled in these wheels. The external
runtime is supplied by `nvidia-cuda-runtime-cu12>=12.9.79,<13`; JAX's CUDA
dependencies are also provisioned separately. CPU-only binaries do not link CUDA.

As with other third-party components, before release a maintainer must review
rights and notices against the **actual candidate contents and source
provenance**, including applicable CUDA terms. Inspect the actual wheel/sdist payload and license metadata,
exclude runtime/driver and standalone toolchain files, and resolve any remaining
rights questions before approval. Do not infer NVIDIA sample-source use merely
from runtime linkage. License-file presence and numerical acceptance are not
legal clearance. Publishing requires separate maintainer approval for both projects.

## Publish only after approval

The publisher handles a **unified two-project release**, not a CPU-only mode.
Version 0.4.2 has been published for both Python projects; future releases must
complete candidate verification, exact-pair acceptance and explicit maintainer
approval before dispatch. The literal stable
`vX.Y.Z` tag must match Python, Cargo and addon source versions at the candidate
commit; development versions are deliberately rejected, not normalized.

Configure PyPI Trusted Publishing for **both `tensor0` and `tensor0-cuda12`**
with this exact GitHub identity:

| Publisher field | Value |
| --- | --- |
| Owner / repository | `yitan1` / `Tensor0` |
| Workflow filename | `publish.yml` |
| GitHub environment | `pypi` |

Each project's owner must configure its Trusted Publisher (a pending publisher
for a new project, or a publisher in an existing project's settings). The addon
project name/ownership and publisher require owner setup for a new project; a missing public page
does not reserve the name. The action can upload both projects using the same
workflow/environment identity only when **both** publishers are configured.
No API mutation or credential provisioning is performed by the verifier.

Both Trusted Publishers are configured for the published 0.4.2 pair. The GitHub
`pypi` environment restricts deployments to `main`; it currently has **no required
reviewers**, so there is no second GitHub environment approval after dispatch.
Explicit maintainer approval before dispatch remains release policy. A required
environment reviewer is an optional additional guard and must be configured
separately: referencing the environment in YAML does **not** enable it. Trusted
Publishing uses OIDC, not a stored PyPI token. Recheck both publisher identities
and environment protections for each release; the verifier does not prove their
external configuration.

### Manual evidence transport and review

Attach one manually prepared asset named `cuda-acceptance.tar.gz` to the GitHub
release for the immutable stable tag. You can prepare it as a draft, but publish
the GitHub release before dispatching the PyPI workflow. The verifier looks up
the release by tag, which can return HTTP 404 for a draft. Confirm that the tag
lookup returns the intended release and asset. Do not supply an external URL. Run the
production [installed-wheel acceptance](cuda.md#manual-installed-wheel-acceptance)
on the clean candidate commit with the exact build-info and **Linux** CPython 3.12 pair:
first CPU-only smoke before installing the addon, then GPU acceptance in the
same environment using that CPU report. Never substitute an experimental report.

Package the two output directories with these exact archive-relative files:

```text
cpu/report.json
cpu/preflight.log
cpu/cpu-smoke.log
gpu/report.json
gpu/preflight.log
gpu/suite-0.log
gpu/suite-0.xml
gpu/suite-1.log
gpu/suite-1.xml
gpu/suite-2.log
gpu/suite-2.xml
```

Do not add an outer archive directory, alternate reports, links or unrelated
files. Preserve original reports and logs unchanged. The CPU runner reports an
empty `suites` list and writes one `cpu-smoke.log`. Do not add the Linux producer's
JUnit to this manual archive; the verifier downloads it separately.
The production clean-source check is performed in preflight: the report records
`checkout.commit`/`checkout.root`, and consumes `checkout_status` rather than
emitting a `source.is_clean` field. The publisher follows this actual schema.

Review all logs/JUnit, source provenance, driver/device scope and skips before
recording the uploaded asset's numeric ID and the archive's lowercase SHA-256.
The verifier fetches the asset through authenticated GitHub API, checks membership
in the selected tag's release and verifies the pinned archive bytes. It reads
members without extracting or executing them. Reports must have production
`accepted=true`, correct CPU/CUDA modes, exact source/build-info, installed
versions/origins and direct URL wheel hashes. Both core binary hashes must match
the unique native `.so` bytes inside the verified **Linux** CPython 3.12 wheel, not merely
each other. The addon binary hash must likewise match `tensor0_cuda12/_stride_cuda.so`
in the verified addon wheel. Production preflight checks both installed payloads
against their wheel bytes, and records `cuda_binary_sha256` for the addon. CPU
and GPU reports must retain the same environment prefix, interpreter and native
core origin; installing the addon must not substitute a second virtual environment.
The GPU suites must be exactly the three production paths, each once, with zero
exit status, unique JUnit case IDs and no failures/errors. Both the acceptance
runner and the release verifier enforce the reviewed 0.4.1 minimum pass counts
in `MIN_PASSES`, by primitive module and by boundary or TensorMap test function.
Additional cases are allowed. Review coverage before lowering a minimum or
renaming a required group. Only the two production CPU-only skip reasons are
allowed; skips do not count toward coverage. XML and report statistics must agree.

These manually supplied reports are **not cryptographic execution attestation**.
An accepted flag and a pinned hash cannot prove that a human did not fabricate a
report. The archive hash binds reviewed bytes, not independent GPU execution.
The approving maintainer must examine source and logs; no automatic GPU CI, cloud
runner or remote driver modification is added.

### Dispatch and exact-artifact handoff

- [ ] Select successful manual own-repository `main` runs: CPU `artifacts.yml`
  and same-commit CUDA `cuda-build.yml`. Record both run IDs. Path-filtered PR
  CUDA artifacts are not release candidates.
- [ ] Confirm same-commit successful full push or manual CPU CI on own `main`
  for Python 3.12 and 3.15, `Linux native contracts (Python 3.12)` and the blocking
  `Public-package Pyright (Python 3.12)` job. Advisory typing is not
  a substitute. The candidate commit must be an ancestor of `main`.
- [ ] Verify the immutable stable tag and all three source versions agree.
  Never move an existing tag to another candidate.
- [ ] Require all eight CPU producer wheel jobs and assembly to succeed. Each
  ABI must pass exact installed-wheel smoke/examples and native CPU contracts:
  full Python suites on 3.12/3.15, bounded major-operation JIT/AD tests on
  3.13/3.14. Rust/C++ contracts run once per platform as described above.
  Skipped or missing wheel jobs are rejected by publication verification.
- [ ] Check CUDA build and `verify-candidate` jobs and all four
  `Exact CPU candidate + same addon / Python 3.X (no GPU)` jobs succeed.
  Artifact upload and `release_candidate=true` alone are insufficient: upload
  occurs before the ABI matrix finishes. Skipped/missing/failed jobs are rejected.
- [ ] Review production acceptance and upload its archive to the selected release;
  record the asset ID and SHA-256. Confirm rights/metadata and destination.
- [ ] Dispatch `publish.yml` on `main` with `candidate_run_id`,
  `cuda_candidate_run_id`, `release_tag`, `acceptance_asset_id` and
  `acceptance_sha256` only after explicit approval and external publisher setup.

The verify job downloads the two identified artifacts, validates basename-only
unique manifests, rejects extra distributions, and compares all nine duplicate
core files byte-for-byte. It checks wheel/sdist names and metadata versions,
wheel tags, addon core pin and external runtime bound, rejects direct URL
metadata dependencies, and binds build-info to both producer runs and hashes.
It stages **exactly eleven files**: eight original CPU ABI/platform wheels, original CPU
sdist, the repaired `py3-none-manylinux_2_28_x86_64` addon wheel and addon sdist.
No raw Linux addon is accepted. No build or repair occurs in publishing.

The immutable `verified-pypi-dist-<sha>` artifact is the only input to the
publish job in the `pypi` environment, which has **no checkout or build**, only artifact
download and the Trusted Publishing action. Reports and verification hashes
are saved separately as `verified-release-evidence-<sha>` (14-day CI retention);
they are never sent to PyPI. Distribution staging has 7-day CI retention. Keep
the pinned release asset and durable acceptance records beyond CI expiry.

After a successful upload, a separate read-only job compares both PyPI file
lists and SHA-256 values against `verification.json`. It retries missing files
and transient index errors, checks both Linux CPython 3.12 wheel downloads,
runs the CPU smoke test in a fresh environment and resolves the CUDA extra
without installing it. This is not a GPU test. If this job fails, the files
may already be public. Inspect PyPI and rerun **only the failed check**, not
the publication job.

### Partial upload and retries

Uploading two projects/eleven files is **not atomic**. If some files upload and a
later upload fails, do not rebuild, overwrite files, move the tag or blindly
retry with `skip-existing`. Review the existing PyPI filenames and SHA-256 values
against `verification.json` and the immutable staging artifact for both projects.
If any existing file differs, stop and investigate; PyPI versions cannot be
replaced. Only missing files with the exact previously verified bytes may be
retried through a separately reviewed recovery procedure. This workflow does
not add a generic recovery mode or silently skip existing files.

### Maintainer command examples

**Examples only—not authorization to build or publish now.** After explicit
approval for a future stable candidate, record the successful CPU run and use it
as the input to manual CUDA candidate preparation. With the matching tag,
reviewed release evidence asset and both publishers configured:

```bash
# Replace every placeholder with reviewed future release values.
gh workflow run publish.yml --repo yitan1/Tensor0 --ref main \
  -f candidate_run_id=123456789 -f cuda_candidate_run_id=234567890 \
  -f release_tag=vX.Y.Z -f acceptance_asset_id=345678901 \
  -f acceptance_sha256=REVIEWED_LOWERCASE_SHA256
```

Dispatch requires explicit maintainer approval; any separately configured
`pypi` environment review is an additional guard, not the current configuration.
Neither a tag nor a GitHub release automatically publishes. Only after actual publication,
update release status/date and installation links and recheck fresh installs of
the published files. No signing, reproducible-byte builds, universal wheel
portability or independent execution-attestation guarantee is implied.
