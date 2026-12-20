# Experimental CUDA stride backend

Tensor0 can optionally build CUDA implementations of stride Copy, Update,
Accumulation, Dot and Reduction through XLA FFI. CPU-only builds remain the default and do not require a
CUDA toolkit or CUDA runtime. See [development.md](development.md) for source-build
switches. This is a correctness-oriented backend, not a performance recommendation.

Release **0.4.2** requires exact JAX/JAXLIB **0.11.2** and Python **>=3.12**,
with validated ordinary CPython **3.12–3.15** wheels. All four CUDA ABI jobs and
exact-pair A100 (`sm_80`) acceptance passed, with accepted core bytes unchanged.
CUDA 12 retains the existing bounded experimental scope below. Source rebuilds
need matching core/companion versions and 0.11.2 headers, plus fresh exact-byte
CPU/GPU validation. Free-threaded Python is unsupported.

## Supported operations

Copy, Update, Accumulation, Dot and Reduction support **same-dtype float32, float64, complex64 and complex128
storage**. Enable JAX x64 when using float64 or complex128. Integer, boolean,
half/bfloat16 storage and source/result dtype conversion are not supported by
these CUDA paths. Unsupported operations and dtype combinations raise errors
rather than falling back to CPU.

Supported layouts include affine offsets, positive and negative strides, legal
source broadcasting, scalar records, singleton dimensions, multiple records,
empty records, empty storage and batches. Copy/Update destinations must be injective within
each record, and layout producers must supply disjoint destinations across records,
as on CPU. Native validation does not check cross-record disjointness.

### Copy

The output is independent of the source; unwritten regions are zero-initialized.
Copied values preserve their storage bits, including signed zeros and NaN payloads.

### Update

For selected addresses, Update evaluates `alpha * source + beta * base`; unselected
storage preserves base exactly. Alpha and beta independently accept these types:

| Source/base/result storage | Allowed coefficient types |
| --- | --- |
| float32 | int32, float32 |
| float64 | int32, float64 |
| complex64 | int32, float32, complex64 |
| complex128 | int32, float64, complex128 |

Each coefficient can be scalar, a shared length-one operand, or match the storage
batch shape. Weak Python literals use the existing API's normalization against
storage dtype. Strong coefficients retain their type; other combinations,
including int64 and wider-precision coefficients with narrow storage, are rejected.
The types actually presented to the primitive follow JAX's x64 configuration.

Int32 coefficients are converted on the device to the storage's real component
precision, matching CPU Update. Large integers can round during this conversion;
this is not support for integer storage arithmetic. Real coefficients remain
real when scaling complex storage, rather than introducing zero-imaginary
cross-products that would change NaN/Inf behavior.

A zero coefficient skips its term, and a unit coefficient skips multiplication.
Both zero coefficients write positive zero only to selected elements. An empty
selection preserves base regardless of coefficient values. Arithmetic uses
separate real products/additions and the established explicit full-complex FMA
formula; it does not enable fast-math. Ordinary finite results follow dtype
accuracy expectations, not a blanket bitwise CPU/GPU equivalence promise.

The internal FFI result may alias base; JAX protects live inputs, with donation
an explicit outer-JIT choice. Native allows exact source/base/result reuse only
for matching per-element addresses, rejects unsafe partial overlap, and requires
coefficients to be disjoint from output. Zero coefficients do not exempt invalid
buffer relationships from validation.

### Accumulation

Accumulation clears independent output to arithmetic positive zero, then adds
scaled source contributions in original record order. Zero-stride fibers may
have multiple contributions per output, and cross-record overlap stays ordered.
Within one record, the nonzero destination-stride map axes must pass the native
sufficient injectivity proof; otherwise preparation rejects the layout even if
its addresses happen to be unique. Nonzero-stride owner collisions are unsupported.
Holes stay zero. Optional coefficients address original record indices, including
empty records, and use the same type matrix and scalar/shared/batched forms as
Update. Zero skips source contribution arithmetic; one skips multiplication.
Real coefficients remain real. Each contribution is multiplied before addition,
not factored out of a sum. Arithmetic accumulation is not bit-preserving Copy.

Scheduling follows the CPU's safety principle without executing on CPU:

- Proven injective destination maps have parallel output owners.
- Zero destination-stride axes are reduced by one owner per remaining map
  coordinate if that map is proven injective. Short or resource-limited fibers
  are traversed by one owner thread in logical order; selected long fibers use
  multiple threads per owner and a tree reduction.
- Layouts whose map-axis injectivity cannot be proven are rejected before
  launch, even with zero coefficients or an empty batch.

Records normally launch in order on the XLA stream. When the layout producer
guarantees at most one contribution per output address, eligible records can
share a launch. As on CPU, setting the internal `outputs_disjoint` flag requires
injective destinations within each record (checked) and disjoint destinations
across records (guaranteed by the producer).
The inline table handles up to 64 records and 65,535 blocks. Beyond either
limit, unweighted multi-record layouts with at most one contribution per
output use the same block index as Copy and Update. They still add each value to positive
zero, rather than copying its bits. Multi-contribution fibers require ordinary
accumulation without the flag. For single-contribution
layouts with one coefficient dtype, weighted records use successive inline
tables in record order. Mixed coefficient dtypes retain per-record launches.
Output holes are cleared once before the first launch, and zero
coefficients still skip source reads. This does not expand dtype, layout or AD
support.

Version **0.4.0** introduced a new CUDA initialization ABI. Upgrade the core and
companion together; neither is compatible with the other half of the 0.3.0
pair. See [release acceptance](releasing.md).

Parallel fibers use an XLA-owned internal partial buffer, not a native per-call
allocation; each owner combines its partials with the existing output exactly once. No atomics or per-element
index arrays are used. Parallel summation can change floating-point grouping;
neither strategy promises CPU bitwise equality or reproducibility across
architectures. Source, descriptors and coefficients must be disjoint from output;
zero coefficients and empty selections do not exempt invalid metadata or aliases.

### Dot

Dot supports same-dtype left/right/result F32/F64/C64/C128, with one scalar per
batch on GPU. `dotu` multiplies directly; `dotc` conjugates only the left input.
All legal affine read layouts, including repeated addresses, are supported.
Left and right may alias each other; neither may overlap the result.
Empty selections return arithmetic positive zero.

Dot uses one output owner per batch. Single-contribution records use the
common sequential owner/fiber kernel. Longer fibers use 1024-contribution
chunks with a 256-thread tree per chunk. A single chunk writes directly to the
output; multiple chunks use a second kernel to combine their partials with the
previous output once. Records complete in order on the XLA stream. The internal partial buffer is an XLA-owned second result; it is
not returned to the caller. Both strategies share the packed owner/fiber
address representation and static Dot calculation policy with the common
map/reduce kernel used by the other operations. No atomics, native per-call
device allocation, synchronization or per-element address table is used. Real
products and additions are separate RN operations; complex products retain
the explicit FMA expression. Parallel reduction changes the sum grouping from
sequential traversal and does not guarantee bitwise equality with CPU.

### Reduction

Reduction uses same-type F32/F64/C64/C128 storage and the Update coefficient
matrix. Each record separates map axes from reduction axes. Output shapes must
match those roles, and the remaining output map must pass the same injectivity
proof as CPU; repeated source reads are legal. Reduction-axis output strides are
ignored. Output bounds are validated even for empty fibers. Records may overlap
one another and execute in original order; optional coefficients retain original
record indices, including empty records.

Independent output is zero-initialized, including holes. Each output map
coordinate has one owner. Short or resource-limited fibers run sequentially;
selected long fibers use shared chunk partials and an XLA-owned internal
buffer. For Accumulation and Reduction, parallel execution requires at least
256 contributions per owner and at most 2^20 partial slots per batch
(`owners * ceil(contributions / 1024)`); chunks remain 1024 contributions.
This static threshold is based on limited A100 measurements, not a universal
performance guarantee. A finish task combines each owner's existing output exactly once.
Every contribution is multiplied before addition, with the same zero/one and
real/full-complex branches as Accumulation. No atomics are used, and changed
sum grouping does not imply bitwise equality. Unsigned 64-bit descriptor extents retain their full protocol range even
when JAX x64 is disabled. Invalid role/shape/map/count/address/alias metadata is
rejected before output writes.

### Remaining limitations

All five native stride primitives have CUDA paths in the limited dtype scope above.
Existing JAX linear algebra is unchanged.
At the **stride primitive** layer, same-dtype Dot JVP/reverse, Copy reverse,
fixed-coefficient Update input reverse, Reduction source reverse and matching-type
Reduction JVP, and Update coefficient JVP use the existing AD rules. Input reverse
AD requires the differentiated view's nonzero-stride map axes to pass the
injectivity check; zero-stride broadcast repetition remains supported. Forward
repeated reads remain legal, but nonzero-stride overlapping input reverse AD is
unsupported. Update/Accumulation/Reduction coefficient VJPs are supported only when the
resulting Dot operands and result all have the same supported dtype. In
particular **real coefficients with complex storage still fail in coefficient
VJP**, because that requests complex Dot inputs and a real result. Wider/mixed
precision paths also remain unsupported; no implicit cast expands this scope.
High-level structural plans can also produce unsupported coefficient dtypes:
for example, an SU2 grouped trace with JAX x64 enabled can generate float64
coefficients even for float32/complex64 storage. That path is rejected rather
than silently narrowing the plan's coefficients. The bounded high-level acceptance matrix below does not establish general
TensorMap GPU support. Primitive restrictions do not automatically apply to
high-level operations that use only JAX arithmetic.
Existing complex AD conventions are retained without extra conjugation.
**Full GPU reverse AD/grad/VJP support is not provided.** Multi-GPU execution,
general CUDA Graph support and performance improvements are not claimed. Native
Copy and Update capture/replay contracts and an explicitly forced JAX Update
CUDA Graph path have been tested; default JAX execution is not asserted to use
CUDA Graphs.

## Tested high-level TensorMap subset

The public-API tests in `tests/tensor/test_cuda_integration.py` ran on an A100
with JAX/JAXLIB 0.11.2 for published 0.4.2 acceptance (**72 passed**).
Historical 0.2.0 acceptance used JAX/JAXLIB 0.10.1. They compare explicit
CPU and CUDA placements, check returned arrays' device residency and dtypes,
and inspect CUDA native targets for
nontrivial transforms and trace. Small dense/sign/reconstruction oracles supplement
the CPU comparisons. This is a representative acceptance matrix, **not support
for every sector, shape, contraction topology or AD composition**.

All positive cases below use **`jax.default_matmul_precision("highest")`**.
Tensor0 does not set a global precision policy. Since 0.4.1, grouped fusion-tree
recoupling uses `HIGHEST` locally when no policy is set. Explicit policies,
including `"default"`, apply to that product too. Reduced-precision GPU matrix products
can increase errors in complex64 composition and batched SU2 recoupling even
without native stride execution. To request high precision for both:

```python
with jax.enable_x64(False), jax.default_matmul_precision("highest"):
    result = jax.jit(operation)(tensor)  # tensor storage already on CUDA
```

Use `jax.enable_x64(True)` for the wide-storage cases; disabling x64 is not a
valid float64/complex128 test.

| Test group | Sector/space sample | Storage and x64 configuration |
| --- | --- | --- |
| Main forward and AD matrix | Trivial dimension 2; U1 charges 0 and 1 (multiplicity 1); SU2 spin-half (multiplicity 1). Two outgoing and two incoming legs | F32/C64 with x64=False; F64/C128 with x64=True |
| Fermionic signs | FermionParity: two outgoing odd legs | F32 with x64=False; C128 with x64=True |
| Scale coefficient VJP | U1 charges 0 and 1, one outgoing/incoming leg | Same four storage/x64 pairs as the main matrix |
| Linear algebra forward reconstruction | U1 charges 0 and 1, or SU2 spins 0 and 1/2, multiplicities 2 and 1; one outgoing/incoming leg | F64/C128 with x64=True only |

For the main matrix, the crossing permutation is `((1, 2), (0, 3))`; the SU2
case includes multi-tree recoupling. Trace joins legs 1 and 3, leaving legs 0 and
2. The contraction joins both input legs of one tensor to both output legs of
another and is checked against composition; arbitrary networks and partial
contraction topologies are not covered by this matrix.

| Public operation | Verified execution / AD within those samples |
| --- | --- |
| `permute`, `transpose`, `adjoint` | JIT forward for all three; `permute` additionally has JVP and external `vmap` over packed storage |
| `scale`, `add`, `inner` (also the implementation of `dot`), `norm` | JIT forward; separate `scale` coefficient VJP checks described below |
| Composition (`@`) and `tensorcontract` | JIT forward; input `grad` of the real composition loss `real(inner(t @ t, t @ t))` |
| `tensortrace` | JIT forward and input VJP, including complex cotangents |
| Fermionic `permute`, `twist`, `flip` | JIT odd swap/twist signs, double-forward flip sign and forward/inverse flip roundtrip; input grad of the real odd-swap loss only |
| `qr_compact`, `svd_compact`, `eigh_full`, `left_solve` | Small JIT forward reconstruction/residual checks only; no decomposition/solve AD claim |

AD comparisons use JAX's existing complex cotangent convention. A real-valued
loss on complex storage is **not** a holomorphic differentiation claim. Vmap and
AD in one row must not be inferred for the other operations.

### High-level versus primitive coefficient gradients

`TensorMap.scale` and `add` use JAX elementwise arithmetic; `inner`/`dot` use
weighted blockwise `jnp.vdot`. They do **not** call stride Update or Dot just
because the operation names resemble them. Public `scale` coefficient VJP is
verified for matching-type coefficients **and for real coefficients with complex
storage** in the four storage/x64 configurations above. This does not remove the
native stride coefficient-VJP limitation: Update/Accumulation/Reduction with
complex storage and real coefficient gradients still request an unsupported
mixed-result native Dot.

The SU2 trace sample with **F32/C64 storage and x64=True** explicitly rejects
strong F64 structural coefficients on CUDA. It is not silently narrowed or
skipped. This does not imply that every SU2 operation with that configuration
fails; the restriction is on the coefficient types actually produced by a plan.

Other sector families/products, broader duality/braiding/network cases, additional
batching/AD combinations, decomposition AD and mixed storage/result dtypes remain
outside this high-level acceptance matrix. Multi-GPU, high-level TensorMap CUDA
Graph integration, sanitizer, other toolchains/architectures and performance remain
unverified, not silently classified as passing.

## Execution and ownership

Compilation platform determines the CPU or CUDA target, including through custom
partitioning. The unified core always contains CPU execution and the dynamic
loader. Installing matching `tensor0-cuda12` enables CUDA without rebuilding or
replacing the core. The published `tensor0[cuda12]` extra pins
`tensor0-cuda12==0.4.2` and `jax[cuda12]==0.11.2`; both distributions are available
on PyPI as version `0.4.2`. Published CPU 0.1.0 does not support this discovery contract.

The addon ships the C-ABI `tensor0_cuda12/_stride_cuda.so` backend, the MIT
license and the vendored JAXLIB license. It depends on the external
`nvidia-cuda-runtime-cu12>=12.9.79,<13` package. Distribution
metadata locates its library and matching actual core/addon versions are checked
before CDLL. Presence probes do not load libraries or query devices. Missing
addon retains CPU-only registration/statistics; wrong versions or missing ELF,
runtime, and resident cudart conflicts fail explicitly when registration is
requested. CPU operations do not need CUDA. Driver/GPU and GPU JAX are needed
only for execution. Release 0.4.2 requires exact JAX/JAXLIB and vendored headers
0.11.2. Historical 0.2.0 requires JAX/JAXLIB and headers 0.10.1; do not mix
binaries or runtime pins between these releases.

This published split remains experimental. The original 0.4.2 core/addon pair
passed Linux wheel CPU regression (**7,772 passed, 924 skipped**, excluding
standalone C++ contracts) and bounded
A100 (`sm_80`) acceptance with runtime 12.9.79: **850 primitive tests passed**
with **10 allowed CPU-only skips**, plus **18 boundary** and **72 TensorMap**
tests. All published distribution hashes match the accepted artifacts, and
addon installation left accepted core bytes unchanged. Historical 0.2.0 also
passed its own bounded acceptance. Neither release establishes compatibility
beyond the documented matrix or a performance guarantee.

Use stride primitives rather than hand-crafted FFI calls. The host attribute
and the XLA-owned device constant must describe the **same** layout. Apply
transformations before encoding either one; never infer Reduction axis roles
from zero strides. Keep i64 metadata even when JAX x64 is disabled.

Executable state owns immutable host metadata, not invocation buffers, device
pointers or streams. Check aliases and buffer sizes before writing. Kernels
may outlive the host call, so they must not retain pointers into host state.
Asynchronous errors can surface at a later JAX synchronization.

The producer, not native validation, guarantees disjoint writes across map
records. Do not group overlapping accumulations: record order is significant.

## Reproducible CUDA execution diagnostic

The bounded script described in [benchmarks/README.md](https://github.com/yitan1/Tensor0/blob/main/benchmarks/README.md)
measures Copy, Update, Dot, Accumulation and Reduction on the installed CUDA
backend. It covers short and long fibers, single and multiple owners, multiple
Dot records and conjugated complex Dot. It checks an independent NumPy result,
preloads input buffers, compiles before warmup, and synchronizes every timed
call. Reported latency includes JAX invocation and synchronization, not just
kernel time; compile time is reported separately. Results from different builds
must use the same GPU, input cases and sampling settings. This is a regression
diagnostic, not a cross-backend or cross-device performance ranking.

## Testing

The TensorMap integration suite runs CPU cases even without a GPU. To verify
CUDA execution, use the installed pair below and run CPU regressions separately.
Source-native contracts require a toolkit and device. A skip is not evidence of
device execution.

### Manual installed-wheel acceptance

CUDA remains experimental. For 0.4.2, the Linux producer ran the installed-wheel
CPU regression. The A100 host ran the CPU baseline and GPU acceptance in the
same environment, adding the companion only after the CPU baseline passed.
Future candidates and source rebuilds require fresh exact-byte evidence.
See [source builds](development.md#optional-cuda-stride-build) and
[artifact acceptance](releasing.md#accept-the-installed-artifacts).
A missing runtime can be fixed before retrying registration; after a companion
constructor failure, restart the process.

Use the manual candidate's `build-info.json` to select both wheels. Never use
a bare `cp312-cp312-*.whl` glob: the same artifact includes macOS wheels.
Check the actual ELF repair and complete the
[licensing review](releasing.md#cuda-distribution-licensing). Repacking or
rebuilding either wheel invalidates prior evidence.

1. Check GPU/CPU/memory occupancy; do not disturb other workloads. Use a new
   independent run directory and a clean checkout of the exact source commit.
2. Verify both artifact hashes and provenance. Create an isolated CPython 3.12
   venv with CPU JAX/JAXLIB 0.11.2 and test dependencies provisioned separately.
   Install **only the exact Linux CPython 3.12 core wheel** named by `build-info.json`,
   outside the checkout. For a release candidate, confirm the matching Linux 3.12
   [CPU regression report](releasing.md#build-and-inspect-distributions) is available
   from the CPU producer. Run the baseline gate below on the GPU host; do not repeat
   the full suite there. For independent builds without matching evidence, run full
   CPU regression separately. Retain logs and origin/version checks.
3. Add only the exact companion wheel and compatible runtime/GPU JAX dependencies
   to that same environment; do not reinstall or rebuild the core. Verify the core
   binary SHA-256 remains unchanged. Published 0.1.0 is not an acceptable core.
4. Run the GPU gate with both wheels and the retained CPU report:

```bash
/absolute/venv/bin/python -I /absolute/checkout/.github/scripts/cuda_acceptance.py \
    --cpu-only --wheel /absolute/core.whl --build-info /absolute/build-info.json \
    --output /absolute/cpu-baseline
# After adding the addon/runtime/GPU JAX to the same environment:
/absolute/venv/bin/python -I /absolute/checkout/.github/scripts/cuda_acceptance.py \
    --wheel /absolute/core.whl --cuda-wheel /absolute/addon.whl \
    --cpu-report /absolute/cpu-baseline/report.json \
    --build-info /absolute/build-info.json --output /absolute/gpu-reports
```

Retain both reports, logs and JUnit files for
[review](releasing.md#manual-evidence-transport-and-review). CPU smoke does not
replace full CPU regression or establish GPU support. Conversely, hosted CPU
regression is not a full CPU run on the GPU host.

### Optional source-native contracts

Standalone native contracts are a complementary **source test, not an installed
wheel test**. With an existing toolkit and compatible device, run from the
matching checkout using a separately provisioned test environment:

```bash
NVCC=/usr/local/cuda/bin/nvcc CUDA_HOME=/usr/local/cuda TENSOR0_CUDA_ARCH=sm_80 \
    /absolute/source-test-venv/bin/python -m pytest tests/stride/native/cuda -ra
```

Require no unexpected skips and retain the command, results, NVCC version,
architecture, driver/device, source commit and candidate hashes. These contracts
compile source executables and cannot replace actual-wheel GPU acceptance.
