"""Native availability and expected backend contracts for stride tests."""

from importlib.metadata import version

import jax
import numpy as np
import pytest

from tensor0 import _native


CUDA_COEFFICIENT_PAIRS = [(storage, coefficient) for storage, coefficients in (
    ("float32", ("int32", "float32")), ("float64", ("int32", "float64")),
    ("complex64", ("int32", "float32", "complex64")),
    ("complex128", ("int32", "float64", "complex128")),
) for coefficient in coefficients]


def stride_backend(array):
    return {"cpu": "cpu", "gpu": "cuda"}[array.device.platform]


def check_cuda_rejection(source, call, *, result_dtype=None, coefficient=None, op="accumulation"):
    """Exercise unsupported CUDA signatures; return False to run the normal oracle."""
    if stride_backend(source) != "cuda":
        return False
    dtype = source.dtype.name
    result = dtype if result_dtype is None else np.dtype(result_dtype).name
    if dtype != result or dtype not in ("float32", "float64", "complex64", "complex128"):
        reason = rf"supports only same-dtype .*; got {dtype} -> {result}"
    elif coefficient is not None and (dtype, coefficient.dtype.name) not in CUDA_COEFFICIENT_PAIRS:
        reason = rf"[0-9]+ coefficient dtype {coefficient.dtype} is not supported"
    else:
        return False
    with pytest.raises(NotImplementedError, match=rf"native CUDA {op} {reason}"):
        call()
    return True


def cuda_device_or_skip():
    """Skip optional GPU tests when the extension or device is unavailable."""
    if not _native._stride_cuda_available():
        pytest.skip("CUDA extension unavailable")
    try:
        devices = jax.devices("cuda")
    except RuntimeError:
        pytest.skip("CUDA device is unavailable")
    if not devices:
        pytest.skip("CUDA device is unavailable")
    return devices[0]


def native_available() -> bool:
    return (
        hasattr(_native, "_stride_native_registration")
        and _native._stride_ffi_available()
        and _native._stride_ffi_build_versions() == (jax.__version__, version("jaxlib"))
    )
