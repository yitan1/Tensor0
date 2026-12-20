# Tensor0 Standard Benchmarks

This suite contains reproducible Tensor0 performance-regression benchmarks.
Keep scalable workload parameters separate from fixed diagnostics. Add an
execution mode in [the shared scenario specs](_specs.py) rather than duplicating
the domain workloads.

## Retained snapshot

See the [retained report](results/report.md) and [raw results and samples](results/results.json).
The current default CPU data is an **exploratory snapshot on a non-isolated
workstation**, not an interference-free formal baseline. It records the loaded
`333de65` native artifact, not unbuilt workspace native changes; successful
timing is not numerical validation.

Commands writing to these paths **overwrite the retained snapshot**. Review
the [publication convention](../README.md#retained-results) before replacement.

## Running benchmarks

Use the project environment through `uv`:

```sh
uv run python -m benchmarks.standard --list-scenarios
uv run python -m benchmarks.standard --quick --json
```

### Strict single-worker CPU runs

BLAS/OpenMP environment variables and XLA Eigen flags do **not** constrain
Tensor0's independent native stride worker limit. The standard CLI does not
set that limit. To reproduce a strict CPU run without adding a new CLI option,
use the existing API in the same process before running the module:

```sh
env JAX_PLATFORMS=cpu \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  JULIA_NUM_THREADS=1 CROSS_BACKEND_THREADS=1 \
  OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE \
  XLA_FLAGS=--xla_cpu_multi_thread_eigen=false \
  taskset -c 2 .venv/bin/python -c \
  'import runpy; from tensor0._stride import set_num_threads, get_num_threads; set_num_threads(1); assert get_num_threads() == 1; runpy.run_module("benchmarks.standard", run_name="__main__")' \
  --json-output benchmarks/standard/results/results.json \
  --markdown benchmarks/standard/results/report.md
```

CPU2 is an example, not a portable default: check the allowed cpuset and that
CPU's SMT sibling for occupation before pinning. Runtime helper OS threads may
still exist; the native limit is a worker upper bound. This CPU recipe does not
change CUDA execution. Record the queried native limit and actual loaded
extension identity alongside results; successful timing is not numerical
validation.

Use `uv run python -m benchmarks.standard --help` for selection and output
options. Check available memory before using `--all`: functional permutations
keep both input and output live, and large tensor-network cases can require
substantially more memory.

## Measurement boundary

Scenario factories construct inputs and operations before timing. Optional
per-iteration setup, such as clearing a metadata or JAX cache for a cold
scenario, also runs before the timer starts. The timed region contains only the
operation and synchronization needed to make asynchronous work complete.

Cold compile scenarios therefore include compilation and execution, but not the
cache-clearing call. Cached JAX scenarios compile and synchronize once in the
factory before measurements begin.

MPO, PEPO, and MERA use fixed index graphs, space-distribution rules, and
expression contraction trees. Space and seeded random-tensor construction are
outside timing. The fully contracted result is kept as a rank-zero `TensorMap`;
scalar extraction is not timed. Exact dimensions, sigmas, contraction orders,
and support-file hashes are recorded in the result metadata.

Tensor0's `@`, `svd_compact`, and `permute` operations are functional, so result
allocation remains inside the timed region.

Benchmark results are local profiling and regression evidence. They are not
cross-library or hardware-independent performance claims.

## Focused Affine Update Check

Run `uv run python -m benchmarks.standard.diagnostics.stride_update --size 512 --repeats 30`
to compare contiguous and transposed conversion, assignment, accumulation,
weighted update, scaling, and JVP execution. It also compares fresh maps and
updates across contiguous, transposed, broadcast, and rank-4 layouts with
complete and partial coverage, identity mappings, and explicit factors.
The layout matrix covers float16, float32, and complex64. The diagnostic uses
native Copy, address accumulation, and Update; coefficients are separate from
layout records. It measures operation performance, not specialized kernel
selection or parity with the old backend.
The JSON output includes synchronized timing and compiled allocation
statistics, not legacy native-call counters; compare timing on the same
idle machine after warming both builds. This diagnostic is independent of the
standard scenario runner.
