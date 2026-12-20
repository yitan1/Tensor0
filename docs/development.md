# Development

## Local Setup

Start with the [source build prerequisites](installation.md#source-build-prerequisites).
From a checkout, install the test and plotting dependencies, then build the
editable CPU extension:

```bash
uv sync --group dev --group bench --no-install-project
uv run --no-sync maturin develop
```

The default build needs no CUDA toolkit. Rebuild after changing native code,
runtime pins or vendored headers. When migrating to a newer Python ABI, use a
current uv and refresh the ignored lockfile if it selects packages without
compatible wheels. Check that the interpreter is a final, non-free-threaded
CPython release.

### Native build profiles

Cargo shares its job budget with the C++ compiler. On memory-limited hosts,
set `CARGO_BUILD_JOBS=1` before building; one numerical unit can consume
several GiB. This does not set the runtime thread count.

Use `maturin develop --release` for measurements. To vary C++ optimization
without changing the Rust profile, set `TENSOR0_CXX_OPT_LEVEL` instead of
`CXXFLAGS`. Compare performance on the same workload and machine. For cache
diagnostics, use `maturin build --release -vv`. Parallel unit times overlap;
do not add them to estimate elapsed time.

## Optional CUDA stride build

The checkout's `cuda12` extra resolves the local companion; `--no-sources`
selects the published dependency instead. To test the companion's packaging,
build from its own extracted sdist outside the checkout:

```bash
uv build --sdist crates/tensor0-cuda12 --out-dir /tmp/addon-dist
# Replace the path with the extracted source directory.
CUDA_HOME=/usr/local/cuda TENSOR0_CUDA_ARCH=sm_80 \
    uv build --wheel /absolute/extracted/addon --out-dir /tmp/addon-dist
```

Use a clean build after replacing toolkit components such as `ptxas`.
The raw Linux wheel is not a release candidate. Follow
[installed-wheel acceptance](cuda.md#manual-installed-wheel-acceptance)
for the matching pair.

## Verification

Run from the environment above. Fetch Cargo dependencies first if the offline
build fixtures have not been used on this machine. Without the `bench` group,
plotting tests can skip.

```bash
.venv/bin/python .github/scripts/check_maintenance.py
uv run --no-sync cargo test --workspace
uv run --no-sync pytest tests -q -ra
uv run --no-sync python examples/basic_usage.py
uv run --no-sync python examples/contractions.py
uv run --no-sync pyright src examples benchmarks
```

For a clean rebuild of standalone C++ contracts after system header or
library changes, run
`uv run --no-sync pytest tests/stride/native/cpp/test_contracts.py --cache-clear`.
Use [CUDA testing](cuda.md#testing) for device runs. A skip is not a pass.

### Daily CI triggers and required checks

Require **CI result** and **Strict documentation check** in branch protection.
Check the [CI workflow](https://github.com/yitan1/Tensor0/blob/main/.github/workflows/ci.yml)
for the blocking jobs; the broader Pyright report including tests is advisory.
If the [change classifier](https://github.com/yitan1/Tensor0/blob/main/.github/scripts/ci_changes.py)
skips CPU verification on a release candidate, manually dispatch **CI** on
`main` at that commit. Use the [release checklist](releasing.md) for installed
artifacts. The manual macOS validation workflow is not a release producer.

### Stride coverage policy

Choose the test owner by the contract, not the helper. A host lowering check
does not run a GPU kernel; a packed adapter fixture does not exercise a real
TensorMap. Keep the numerical oracle independent of native execution.

The dtype matrices are representative, not exhaustive. Missing coefficients
and typed unit coefficients use different ABI paths. A joint pullback does
not replace a selected-argument test, and an integer constant is not an
active integer tangent. Add the failing combination as a regression.

## Production Stride Routing

Disjointness is directional. Native validation proves injectivity within a
map record; the producer must prove that different records do not write the
same address. Transpose swaps read and write proofs. Repeated reads can
be legal in the forward pass but require a sum in the pullback.

A weighted sum with one contribution is not a bit copy. Preserve skipped
reads for a zero coefficient, addition to positive zero, and cast order.
Do not inspect a device value to specialize a dynamic coefficient. Shared
layout metadata does not imply bitwise agreement between different
parallel summation orders.

## Documentation Site

```bash
uv run --with mkdocs==1.6.1 mkdocs build --strict
```
