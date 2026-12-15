"""Independent, lazy registration of native CPU and CUDA handlers."""

from importlib.metadata import version
from threading import Lock

import jax

from ... import _native


_STORAGE_SUFFIXES = {
    "bool": "pred",
    "int8": "s8", "int16": "s16", "int32": "s32", "int64": "s64",
    "uint8": "u8", "uint16": "u16", "uint32": "u32", "uint64": "u64",
    "float16": "f16", "bfloat16": "bf16", "float32": "f32", "float64": "f64",
    "complex64": "c64", "complex128": "c128",
}
_LOCK = Lock()
_REGISTERED: set[str] = set()


def operation_target(operation: str, dtype) -> str:
    if operation not in ("copy", "update", "reduction", "dot", "accumulation"):
        raise NotImplementedError(f"native operation {operation} is not migrated yet")
    suffix = _STORAGE_SUFFIXES.get(dtype.name)
    if suffix is None:
        raise NotImplementedError(f"native {operation} does not support {dtype}")
    target = f"tensor0_stride_{operation}_{suffix}_cpu_v1"
    with _LOCK:
        if target in _REGISTERED:
            return target
        if not hasattr(_native, "_stride_native_registration") or not _native._stride_ffi_available():
            raise RuntimeError("native CPU execution is unavailable; rebuild the extension")
        if _native._stride_ffi_build_versions() != (jax.__version__, version("jaxlib")):
            raise RuntimeError("native was built for different JAX versions; rebuild the extension")
        registration = _native._stride_native_registration()
        prefix = operation + "_" if operation in ("reduction", "dot", "accumulation") else ""
        if not _REGISTERED:
            jax.devices("cpu")
            jax.ffi.register_ffi_type(
                "tensor0_stride_prepared_v1",
                {"type_id": registration["type_id"], "type_info": registration["type_info"]},
                platform="cpu",
            )
        jax.ffi.register_ffi_target(
            target,
            {"instantiate": registration[prefix + "instantiate"], "execute": registration[f"{operation}_{suffix}"]},
            platform="cpu", api_version=1,
        )
        _REGISTERED.add(target)
    return target


_CUDA_REGISTERED: set[str] = set()
_CUDA_COEFFICIENTS = {
    "float32": ("int32", "float32"),
    "float64": ("int32", "float64"),
    "complex64": ("int32", "float32", "complex64"),
    "complex128": ("int32", "float64", "complex128"),
}


def _register_cuda_target(operation: str, dtype) -> str:
    suffix = _STORAGE_SUFFIXES[dtype.name]
    prefix = f"tensor0_stride_{operation}_"
    target = f"{prefix}{suffix}_cuda_v1"
    with _LOCK:
        if target in _CUDA_REGISTERED:
            return target
        if (not hasattr(_native, "_stride_cuda_registration")
                or not hasattr(_native, "_stride_cuda_available")
                or not _native._stride_cuda_available()):
            raise RuntimeError(f"native CUDA {operation} is unavailable; install 'tensor0[cuda12]'")
        if _native._stride_ffi_build_versions() != (jax.__version__, version("jaxlib")):
            raise RuntimeError("native was built for different JAX versions; rebuild the extension")
        registration = _native._stride_cuda_registration()
        # Each CUDA operation shares one prepared type across all its storage dtypes.
        if not any(name.startswith(prefix) for name in _CUDA_REGISTERED):
            jax.ffi.register_ffi_type(
                f"tensor0_stride_cuda_{operation}_prepared_v1",
                {"type_id": registration[f"{operation}_type_id"],
                 "type_info": registration[f"{operation}_type_info"]},
                platform="CUDA",
            )
        jax.ffi.register_ffi_target(
            target, {"instantiate": registration[f"{operation}_instantiate"],
                     "execute": registration[f"{operation}_{suffix}"]},
            platform="CUDA", api_version=1,
        )
        _CUDA_REGISTERED.add(target)
    return target


def _cuda_storage_target(operation: str, source_dtype, result_dtype, coefficients=()) -> str:
    if source_dtype != result_dtype or result_dtype.name not in _CUDA_COEFFICIENTS:
        raise NotImplementedError(
            f"native CUDA {operation} supports only same-dtype F32/F64/C64/C128 storage; "
            f"got {source_dtype} -> {result_dtype}")
    # Coefficient dtypes are not part of the target name. Validate even on cache hits.
    allowed = _CUDA_COEFFICIENTS[result_dtype.name]
    for name, dtype in coefficients:
        if dtype.name not in allowed:
            raise NotImplementedError(
                f"native CUDA {operation} {name} coefficient dtype {dtype} is not supported "
                f"for {result_dtype}; expected one of {allowed}")
    return _register_cuda_target(operation, result_dtype)


def cuda_copy_target(source_dtype, result_dtype) -> str:
    return _cuda_storage_target("copy", source_dtype, result_dtype)


def cuda_update_target(source_dtype, base_dtype, alpha_dtype, beta_dtype) -> str:
    return _cuda_storage_target("update", source_dtype, base_dtype,
                                (("alpha", alpha_dtype), ("beta", beta_dtype)))


def cuda_accumulation_target(source_dtype, result_dtype, *coefficient_dtypes) -> str:
    return _cuda_storage_target("accumulation", source_dtype, result_dtype, enumerate(coefficient_dtypes))


def cuda_dot_target(source_dtype, right_dtype, result_dtype) -> str:
    if right_dtype != result_dtype or source_dtype != result_dtype or result_dtype.name not in _CUDA_COEFFICIENTS:
        raise NotImplementedError(
            "native CUDA dot supports only same-dtype F32/F64/C64/C128 inputs and result; "
            f"got {source_dtype}, {right_dtype} -> {result_dtype}")
    return _register_cuda_target("dot", result_dtype)


def cuda_reduction_target(source_dtype, result_dtype, *coefficient_dtypes) -> str:
    return _cuda_storage_target("reduction", source_dtype, result_dtype, enumerate(coefficient_dtypes))
