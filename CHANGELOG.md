# Changelog

User-facing changes are recorded here. Before 1.0, patch releases preserve the
documented public API; breaking changes require a minor release and migration
notes. See [Support and compatibility](docs/support.md).

## 0.4.2 — 2026-12-17

Available on [PyPI](https://pypi.org/project/tensor0/0.4.2/), with the optional
[tensor0-cuda12 companion](https://pypi.org/project/tensor0-cuda12/0.4.2/).
See the [GitHub release](https://github.com/yitan1/Tensor0/releases/tag/v0.4.2).

The optional CUDA companion must match the core at 0.4.2. Python and JAX
requirements are unchanged.

### Performance

- Reduce first-call compilations for the default `TensorMap` and
  `DiagonalTensorMap` two-norm by staging the scaled reduction. Unit-weight
  layouts can share a compilation. Floating-point rounding may differ from
  earlier eager execution. [#8](https://github.com/yitan1/Tensor0/issues/8)
- Reduce eager dispatch overhead in grouped fusion-tree transforms by reshaping
  scalar coefficients before JAX conversion and passing same-dtype native
  coefficients directly to the accumulation primitive.

## 0.4.1 — 2026-12-17

Available on [PyPI](https://pypi.org/project/tensor0/0.4.1/), with the optional
[tensor0-cuda12 companion](https://pypi.org/project/tensor0-cuda12/0.4.1/).
See the [GitHub release](https://github.com/yitan1/Tensor0/releases/tag/v0.4.1).

The optional CUDA companion must match the core at 0.4.1. Python and JAX
requirements are unchanged.

### Fixed

- Reduce round-trip and gradient errors in grouped fusion-tree recoupling by
  using `HIGHEST` when JAX matmul precision is unset. Explicit policies still
  apply, including `jax.default_matmul_precision("default")`. Ordinary matrix
  products in contractions are unchanged.

## 0.4.0 — 2026-12-16

Available on [PyPI](https://pypi.org/project/tensor0/0.4.0/), with the optional
[tensor0-cuda12 companion](https://pypi.org/project/tensor0-cuda12/0.4.0/).
The [GitHub release](https://github.com/yitan1/Tensor0/releases/tag/v0.4.0)
includes checksums and acceptance reports for the published pair.

### Upgrade from 0.3.0

- Upgrade the core and optional CUDA 12 companion together. The CUDA initialization
  ABI changed: neither half of the 0.3.0 pair works with the other half of 0.4.0.
  For source builds, rebuild both from the same revision. Python >=3.12 and
  JAX/JAXLIB 0.11.2 are unchanged. CUDA remains experimental.
- Use JAX arrays for numerical block reads from `SectorVector`. Convert NumPy input
  with `jax.numpy.asarray` before construction. Metadata queries do not read storage.
- Supply finite, nonnegative rank and truncation tolerances. U(1) twice-charges
  and intermediate labels must have a representable dual; the minimum signed
  64-bit integer is not a valid charge. Invalid fusion trees and overflowing
  space dimensions are now rejected rather than used to construct layouts.

### Added

- Save and restore ordinary unbatched `TensorMap` values with Python pickle.
  Load only trusted files. Enable JAX x64 before loading 64-bit values;
  device placement and sharding are not serialized.
- Select the SVD algorithm with a keyword argument or use `matrix_svd` directly.
  Compact and truncated SVD also accept a callable for individual matrix blocks.
  See the [usage guide](docs/usage.md) for supported algorithms and backends.

### Fixes

- Preserve scalar and empty-result dtypes in adjoints, contractions and traces.
  Accumulate half-precision traces and weighted inner products in float32.
  Keep narrow non-Abelian contraction arithmetic independent of layout planning.
- Correct quantum-dimension weighting and truncation at numerical boundaries.
  Complete missing one-sided sectors in full SVD and promote integer and
  boolean inputs before decomposition.
- Preserve repeated-read gradients and promote low-precision pullback products
  before they can overflow. Respect the compilation platform in partitioned
  stride operations. Fix CPU asynchronous execution lifetimes.

### Execution changes

- Batch compatible sector products, factorizations and tree transformations.
  Scale rows or columns directly when composing with a diagonal map.
  Untruncated `svd_trunc` no longer reads singular values back to the host.
- Reuse prepared CPU records and group compatible CUDA operations across
  disjoint records. These changes do not expand the supported CUDA dtypes.
- Batching can reduce compilation and dispatch overhead, but some small QR
  factorizations and large SU(2) permutations can run slower on multithreaded
  CPUs. GPU matrix precision remains caller-controlled; see [CUDA](docs/cuda.md).

## 0.3.0 — 2026-10-14

Available on [PyPI](https://pypi.org/project/tensor0/0.3.0/), with the optional
[tensor0-cuda12 companion](https://pypi.org/project/tensor0-cuda12/0.3.0/),
and as [GitHub Release v0.3.0](https://github.com/yitan1/Tensor0/releases/tag/v0.3.0).
All eleven published distributions match the original accepted bytes: eight
core wheels, one core sdist, one repaired Linux addon wheel and one addon sdist.

### Fixes

- Fix [issue #1](https://github.com/yitan1/Tensor0/issues/1): homogeneous
  `TensorMap`, `DiagonalTensorMap` and `SectorVector` pytree batches can be
  stacked and returned from `jax.vmap`, with a validated trailing storage
  dimension and leading `batch_shape`. Public constructors still take 1D
  single-tensor storage; metadata describes one tensor. Use (nested) `vmap` to
  consume every batch axis before single-tensor numerical operations, which
  reject residual batches. Whole-batch scalar-loss `grad`/`value_and_grad`
  applies Riesz weights per tensor. Tensor-valued Jacobian tree products remain
  unsupported; see [homogeneous pytree batches](docs/usage.md#homogeneous-pytree-batches).

### Runtime and migration

- Move to Python **>=3.12** and exact JAX/JAXLIB **0.11.2**, with matching
  vendored XLA FFI headers and native build/runtime guards. Upgrade PyO3 and
  Rust `numpy` to **0.29**; source builds require maturin **>=1.15.0,<2**,
  with **1.15.0** as the fixed validation tool.
- Publish validated ordinary CPython **3.12–3.15** wheels on Linux **x86_64**,
  **glibc >=2.28** (manylinux_2_28), and macOS **15+ ARM64 CPU**. All eight wheel
  jobs and same-commit CI passed, including hosted macOS 15 acceptance. Daily
  Linux CPU CI covers **3.12/3.15**. Free-threaded Python is not supported.
- **Python 3.11 migration:** create a Python 3.12+ environment for this release;
  retain pinned 0.2.0/JAX 0.10.1 when Python 3.11 is required. Install the 0.3.0
  wheels with their pinned runtime rather than independently upgrading JAX in
  an old environment; CUDA users should install the matching 0.3.0 core/addon
  pair. Source users must rebuild the native core against 0.11.2 headers and,
  for CUDA, rebuild the exact-version companion from matching source and repeat
  exact-byte CPU/GPU validation. Do not mix 0.2.0 binaries with 0.3.0 source or
  either runtime pin.
- CUDA 12 remains experimental with the existing bounded operation/dtype/AD
  scope. All four CUDA ABI jobs and exact-pair A100 acceptance passed, with
  accepted core bytes unchanged after addon installation. Production CPU
  regression passed **7,318 tests** (**865 skipped**); GPU primitives passed
  **790 tests** (**10 allowed CPU-only skips**), plus **18 boundary** and
  **72 high-level TensorMap** tests. These results do not expand support or
  promise performance. See [Installation](docs/installation.md),
  [Development](docs/development.md) and [Releasing](docs/releasing.md).

## 0.2.0 — 2026-10-12

Available on [PyPI](https://pypi.org/project/tensor0/0.2.0/), with the optional
[tensor0-cuda12 companion](https://pypi.org/project/tensor0-cuda12/0.2.0/),
and as [GitHub Release v0.2.0](https://github.com/yitan1/Tensor0/releases/tag/v0.2.0).

### Packaging and compatibility

- Add macOS **15+ ARM64 CPU** wheels alongside Linux **x86_64**, **glibc >=2.28**,
  each for CPython **3.11–3.14**. All eight core wheels are built from one shared
  sdist and pass installed-wheel acceptance, including hosted macOS 15 checks.
  Prebuilt wheels require no Rust or C++ compiler.
- Publish the optional, version-paired `tensor0-cuda12` companion. The
  `tensor0[cuda12]` extra installs the addon and GPU JAX; the unified CPU core
  remains usable without CUDA and is not rebuilt or replaced by addon installation.
- Use fixed, SDK-typed local forwarders to the external
  `nvidia-cuda-runtime-cu12>=12.9.79,<13` runtime; no NVIDIA runtime or driver
  libraries are bundled. Tensor0's own code remains MIT, with third-party
  license notices included in the distributions.
- Publish eleven original, accepted distributions without rebuild: eight core
  wheels, one core sdist, one repaired Linux addon wheel and one addon sdist.
  All published file hashes match the accepted artifacts.
- Retain JAX/JAXLIB **0.10.1**, Rust **>=1.87** and C++20 source-build requirements.
  Existing CPU installation commands remain valid; CUDA users need the new
  matching companion, not GPU JAX alone or a 0.1.0 core.

### CUDA scope

- Provide experimental Linux x86_64 CUDA execution for Copy, Update,
  Accumulation, Dot and Reduction, with bounded dtype and differentiation support.
  Exact-pair acceptance covers the documented A100 (`sm_80`) primitive and
  high-level TensorMap subset, not general GPU API coverage, full reverse AD,
  multi-GPU support or a performance guarantee. macOS remains CPU-only;
  Windows and other architectures remain outside the supported scope.

See [Installation](docs/installation.md), [Support and compatibility](docs/support.md)
and [CUDA support](docs/cuda.md) for requirements and restrictions.

## 0.1.0 — 2026-10-10

Initial public release, available on [PyPI](https://pypi.org/project/tensor0/0.1.0/)
and as [GitHub Release v0.1.0](https://github.com/yitan1/Tensor0/releases/tag/v0.1.0).

### Features

- Rust-backed sector, graded-space and fusion-tree metadata with built-in
  Trivial, U(1), cyclic, SU(2), fermionic and selected product sector families.
- JAX-backed ordinary and diagonal tensor maps, symmetry-allowed block access,
  composition, transforms, traces and symmetry-aware contractions, including
  named and integer-label tensor networks.
- Blockwise solves, inverse/pseudoinverse, QR/LQ, SVD, Hermitian eigendecomposition
  and truncation; morphism and explicit-key random constructors.
- JAX pytree, `jit` and differentiation integration, including TensorMap Riesz
  gradient wrappers, within the documented operation-specific boundaries.
- Dense conversion for correctness checks and direct dense-array paths for
  Trivial symmetry; executable examples and reproducible benchmark suites.

### Packaging and compatibility

- Set Python, Rust workspace and citation versions to **0.1.0**.
- Publish tested Linux x86_64 CPU wheels for **CPython 3.11–3.14**,
  **glibc >=2.28** (manylinux_2_28). Wheel installation requires no Rust/C++
  compiler. All five PyPI distribution files (four wheels and one sdist) have
  hashes matching the accepted candidate.
- Pin JAX/JAXLIB to **0.10.1**; source builds require Rust **>=1.87** and C++20.
- Provide CPU CI, typing checks, sdist-to-wheel inspection and isolated installed
  checks, with a manually approved, exact-artifact publication policy.

### Limits

- Experimental, pre-1.0 tensor primitives, not a complete simulation framework
  or a production-readiness/performance guarantee.
- No GenericFusion, anyonic braiding, arbitrary dynamic product sector families,
  automatic contraction-order optimization or mutable public block views.
- Nontrivial dense conversion does not enable generic dense numerical execution.
  Value-dependent truncation runs eagerly; differentiation has documented
  rank/spectrum and operation-specific restrictions.
- CUDA is opt-in and experimental, with a bounded operation/dtype/AD subset;
  CPU verification does not establish CUDA correctness. Other platforms,
  architectures and JAX versions are not supported execution targets.

See [Usage](docs/usage.md), [Contractions](docs/contractions.md) and
[CUDA support](docs/cuda.md) for detailed contracts and restrictions.
