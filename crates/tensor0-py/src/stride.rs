use std::ffi::{c_char, c_void, CStr};

use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyInt, PyTuple};

#[cfg(tensor0_stride_ffi)]
unsafe extern "C" {
    fn Tensor0StrideSumScratchCapacity(
        operation: i32,
        words: *const i64,
        word_count: usize,
        context: *mut c_void,
        callback: unsafe extern "C" fn(*mut c_void, i32, *const i64, usize, *const c_char, usize),
    );
    fn Tensor0StrideDotScratchCapacity(
        words: *const i64,
        word_count: usize,
        context: *mut c_void,
        callback: unsafe extern "C" fn(*mut c_void, i32, *const i64, usize, *const c_char, usize),
    );
    fn Tensor0StridePackOwnerFiber(
        operation: i32,
        words: *const i64,
        word_count: usize,
        context: *mut c_void,
        callback: unsafe extern "C" fn(*mut c_void, i32, *const i64, usize, *const c_char, usize),
    );
    fn Tensor0StridePrepareLayout(
        operation: i32,
        words: *const i64,
        word_count: usize,
        context: *mut c_void,
        callback: unsafe extern "C" fn(*mut c_void, i32, *const i64, usize, *const c_char, usize),
    );
    fn Tensor0StrideGetWorkerLimit() -> u64;
    fn Tensor0StrideSetWorkerLimit(limit: u64);
    fn Tensor0StrideBuiltJaxVersion() -> *const c_char;
    fn Tensor0StrideBuiltJaxlibVersion() -> *const c_char;
    fn Tensor0StrideInstantiateV1Handler() -> *mut c_void;
    fn Tensor0StridePreparedTypeId() -> *mut c_void;
    fn Tensor0StridePreparedTypeInfo() -> *const c_void;
    fn Tensor0StridePreparedCreatedCount() -> u64;
    fn Tensor0StridePreparedDestroyedCount() -> u64;
}

#[cfg(tensor0_stride_ffi)]
#[derive(Default)]
struct PreparedLayoutResult {
    status: i32,
    words: Vec<i64>,
    error: Vec<u8>,
}

// The native bridge calls synchronously, borrowing valid buffers for this call
// only. Reserve fallibly before copying so no allocation panic crosses the ABI.
#[cfg(tensor0_stride_ffi)]
unsafe extern "C" fn receive_prepared_layout(
    context: *mut c_void,
    status: i32,
    words: *const i64,
    word_count: usize,
    error: *const c_char,
    error_size: usize,
) {
    let result = unsafe { &mut *context.cast::<PreparedLayoutResult>() };
    result.status = 2;
    if status == 0 {
        if result.words.try_reserve(word_count).is_err() {
            return;
        }
        if word_count != 0 {
            result
                .words
                .extend_from_slice(unsafe { std::slice::from_raw_parts(words, word_count) });
        }
    } else {
        if result.error.try_reserve(error_size).is_err() {
            return;
        }
        if error_size != 0 {
            result.error.extend_from_slice(unsafe {
                std::slice::from_raw_parts(error.cast::<u8>(), error_size)
            });
        }
    }
    result.status = status;
}

fn address_word(value: &Bound<'_, PyAny>, signed: bool) -> PyResult<i64> {
    // Python's exact int check excludes bool, int subclasses and NumPy scalars.
    if let Ok(integer) = value.cast_exact::<PyInt>() {
        if let Ok(word) = integer.extract::<i64>() {
            if signed || word >= 0 {
                return Ok(word);
            }
        }
    }
    Err(PyValueError::new_err(if signed {
        "layout strides must fit int64"
    } else {
        "layout sizes and offsets must fit nonnegative int64"
    }))
}

fn append_address_words(
    words: &mut Vec<i64>,
    field: &Bound<'_, PyAny>,
    signed: bool,
) -> PyResult<()> {
    // AffineRecord stores tuples. Avoid allocating a Python iterator for each axis list.
    if let Ok(tuple) = field.cast_exact::<PyTuple>() {
        for value in tuple.iter() {
            words.push(address_word(&value, signed)?);
        }
    } else {
        for value in field.try_iter()? {
            words.push(address_word(&value?, signed)?);
        }
    }
    Ok(())
}

/// Encode the V1 address representation. Operation-specific validation stays in the handler.
#[pyfunction]
fn _stride_encode_layout<'py>(
    py: Python<'py>,
    records: &Bound<'py, PyAny>,
    source_size: &Bound<'py, PyAny>,
    output_size: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let mut words = vec![
        1,
        address_word(source_size, false)?,
        address_word(output_size, false)?,
        records.len()? as i64,
    ];
    for record in records.try_iter()? {
        let record = record?;
        let shape = record.getattr(pyo3::intern!(py, "logical_shape"))?;
        let source = record.getattr(pyo3::intern!(py, "source_strides"))?;
        let destination = record.getattr(pyo3::intern!(py, "destination_strides"))?;
        let rank = shape.len()?;
        if source.len()? != rank || destination.len()? != rank {
            return Err(PyValueError::new_err(
                "layout shape and stride ranks must match",
            ));
        }
        words.push(rank as i64);
        words.push(address_word(
            &record.getattr(pyo3::intern!(py, "source_offset"))?,
            false,
        )?);
        words.push(address_word(
            &record.getattr(pyo3::intern!(py, "destination_offset"))?,
            false,
        )?);
        append_address_words(&mut words, &shape, false)?;
        append_address_words(&mut words, &source, true)?;
        append_address_words(&mut words, &destination, true)?;
    }
    Ok(words.into_boxed_slice().into_pyarray(py))
}

/// Fully validate and canonically sort/fuse a semantic V1 descriptor.
/// Accumulation requires provably independent output owners; Reduction
/// preserves its explicit axis roles and unsigned extent bit patterns.
/// Raises ValueError for invalid descriptors and RuntimeError for native failure.
#[pyfunction]
pub fn _stride_prepare_layout(
    py: Python<'_>,
    operation: &str,
    words: Vec<i64>,
) -> PyResult<Py<PyTuple>> {
    #[cfg(tensor0_stride_ffi)]
    {
        let operation = match operation {
            "copy" => 0,
            "update" => 1,
            "dot" => 2,
            "accumulation" => 3,
            "reduction" => 4,
            _ => return Err(PyValueError::new_err("unsupported stride layout operation")),
        };
        let mut result = PreparedLayoutResult {
            status: 2,
            ..Default::default()
        };
        // No pointers escape this synchronous call, including the stack context.
        unsafe {
            Tensor0StridePrepareLayout(
                operation,
                words.as_ptr(),
                words.len(),
                (&mut result as *mut PreparedLayoutResult).cast(),
                receive_prepared_layout,
            );
        }
        if result.status != 0 {
            let message = if result.error.is_empty() {
                "native stride layout preparation failed".into()
            } else {
                String::from_utf8_lossy(&result.error).into_owned()
            };
            return Err(if result.status == 1 {
                PyValueError::new_err(message)
            } else {
                PyRuntimeError::new_err(message)
            });
        }
        Ok(PyTuple::new(py, result.words)?.unbind())
    }
    #[cfg(not(tensor0_stride_ffi))]
    {
        let _ = (py, operation, words);
        Err(PyRuntimeError::new_err(
            "native stride layout preparation is unavailable",
        ))
    }
}

fn pointer_capsule(py: Python<'_>, pointer: *mut c_void) -> PyResult<Py<PyAny>> {
    if pointer.is_null() {
        return Err(PyRuntimeError::new_err(
            "Tensor0 stride FFI returned a null pointer",
        ));
    }
    let capsule = unsafe { pyo3::ffi::PyCapsule_New(pointer, std::ptr::null(), None) };
    if capsule.is_null() {
        return Err(PyErr::fetch(py));
    }
    Ok(unsafe { Bound::<PyAny>::from_owned_ptr(py, capsule) }.unbind())
}

// CUDA symbols are resolved from the optional companion, never linked into core.
mod cuda {
    use super::*;
    use pyo3::sync::PyOnceLock;

    #[cfg_attr(not(target_os = "macos"), link(name = "dl"))]
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    macro_rules! symbol_table {
        ($($name:ident -> $result:ty;)+) => {
            #[allow(non_snake_case)]
            pub(super) struct Symbols {
                // Retain both CDLLs for as long as any capsule can be used.
                _libraries: Py<PyAny>,
                $(pub(super) $name: unsafe extern "C" fn() -> $result,)+
            }

            impl Symbols {
                #[allow(non_snake_case)]
                fn load(py: Python<'_>) -> PyResult<Self> {
                    let libraries = py.import("tensor0._stride._ffi._cuda")?
                        .getattr("_load_cuda_library")?.call0()?;
                    let handle: usize = libraries.get_item(1)?.getattr("_handle")?.extract()?;
                    $(let $name = unsafe {
                        dlsym(handle as *mut c_void,
                            concat!(stringify!($name), "\0").as_ptr().cast())
                    };
                    if $name.is_null() {
                        return Err(PyRuntimeError::new_err(concat!(
                            "Tensor0 CUDA companion is missing symbol: ", stringify!($name))));
                    })+
                    // Publish only after every required symbol has been validated.
                    Ok(Self {
                        _libraries: libraries.unbind(),
                        $($name: unsafe { std::mem::transmute::<*mut c_void,
                            unsafe extern "C" fn() -> $result>($name) },)+
                    })
                }
            }
        };
    }

    symbol_table! {
        Tensor0StrideCudaCopyInstantiateV2Handler -> *mut c_void;
        Tensor0StrideCudaCopyPreparedTypeId -> *mut c_void;
        Tensor0StrideCudaCopyPreparedTypeInfo -> *const c_void;
        Tensor0StrideCudaCopyPreparedCreatedCount -> u64;
        Tensor0StrideCudaCopyPreparedDestroyedCount -> u64;
        Tensor0StrideCudaCopyF32V1Handler -> *mut c_void;
        Tensor0StrideCudaCopyF64V1Handler -> *mut c_void;
        Tensor0StrideCudaCopyC64V1Handler -> *mut c_void;
        Tensor0StrideCudaCopyC128V1Handler -> *mut c_void;
        Tensor0StrideCudaUpdateInstantiateV2Handler -> *mut c_void;
        Tensor0StrideCudaUpdatePreparedTypeId -> *mut c_void;
        Tensor0StrideCudaUpdatePreparedTypeInfo -> *const c_void;
        Tensor0StrideCudaUpdatePreparedCreatedCount -> u64;
        Tensor0StrideCudaUpdatePreparedDestroyedCount -> u64;
        Tensor0StrideCudaUpdateF32V1Handler -> *mut c_void;
        Tensor0StrideCudaUpdateF64V1Handler -> *mut c_void;
        Tensor0StrideCudaUpdateC64V1Handler -> *mut c_void;
        Tensor0StrideCudaUpdateC128V1Handler -> *mut c_void;
        Tensor0StrideCudaDotInstantiateV1Handler -> *mut c_void;
        Tensor0StrideCudaDotPreparedTypeId -> *mut c_void;
        Tensor0StrideCudaDotPreparedTypeInfo -> *const c_void;
        Tensor0StrideCudaDotPreparedCreatedCount -> u64;
        Tensor0StrideCudaDotPreparedDestroyedCount -> u64;
        Tensor0StrideCudaDotF32V1Handler -> *mut c_void;
        Tensor0StrideCudaDotF64V1Handler -> *mut c_void;
        Tensor0StrideCudaDotC64V1Handler -> *mut c_void;
        Tensor0StrideCudaDotC128V1Handler -> *mut c_void;
        Tensor0StrideCudaAccumulationInstantiateV2Handler -> *mut c_void;
        Tensor0StrideCudaAccumulationPreparedTypeId -> *mut c_void;
        Tensor0StrideCudaAccumulationPreparedTypeInfo -> *const c_void;
        Tensor0StrideCudaAccumulationPreparedCreatedCount -> u64;
        Tensor0StrideCudaAccumulationPreparedDestroyedCount -> u64;
        Tensor0StrideCudaAccumulationF32V1Handler -> *mut c_void;
        Tensor0StrideCudaReductionInstantiateV1Handler -> *mut c_void;
        Tensor0StrideCudaReductionPreparedTypeId -> *mut c_void;
        Tensor0StrideCudaReductionPreparedTypeInfo -> *const c_void;
        Tensor0StrideCudaReductionPreparedCreatedCount -> u64;
        Tensor0StrideCudaReductionPreparedDestroyedCount -> u64;
        Tensor0StrideCudaReductionF32V1Handler -> *mut c_void;
        Tensor0StrideCudaAccumulationF64V1Handler -> *mut c_void;
        Tensor0StrideCudaReductionF64V1Handler -> *mut c_void;
        Tensor0StrideCudaAccumulationC64V1Handler -> *mut c_void;
        Tensor0StrideCudaReductionC64V1Handler -> *mut c_void;
        Tensor0StrideCudaAccumulationC128V1Handler -> *mut c_void;
        Tensor0StrideCudaReductionC128V1Handler -> *mut c_void;
    }

    pub(super) fn symbols(py: Python<'_>) -> PyResult<&'static Symbols> {
        static SYMBOLS: PyOnceLock<Symbols> = PyOnceLock::new();
        SYMBOLS.get_or_try_init(py, || Symbols::load(py))
    }
}

#[pyfunction]
pub fn _stride_cuda_available(py: Python<'_>) -> PyResult<bool> {
    py.import("tensor0._stride._ffi._cuda")?
        .getattr("_cuda_companion_present")?.call0()?.extract()
}

#[pyfunction]
pub fn _stride_cuda_registration(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let registration = PyDict::new(py);
    if !_stride_cuda_available(py)? { return Ok(registration.into()); }
    let symbols = cuda::symbols(py)?;
    for (name, handler) in [
        ("copy_instantiate", unsafe { (symbols.Tensor0StrideCudaCopyInstantiateV2Handler)() }),
        ("copy_type_id", unsafe { (symbols.Tensor0StrideCudaCopyPreparedTypeId)() }),
        ("copy_type_info", unsafe { (symbols.Tensor0StrideCudaCopyPreparedTypeInfo)().cast_mut() }),
        ("copy_f32", unsafe { (symbols.Tensor0StrideCudaCopyF32V1Handler)() }),
        ("copy_f64", unsafe { (symbols.Tensor0StrideCudaCopyF64V1Handler)() }),
        ("copy_c64", unsafe { (symbols.Tensor0StrideCudaCopyC64V1Handler)() }),
        ("copy_c128", unsafe { (symbols.Tensor0StrideCudaCopyC128V1Handler)() }),
        ("update_instantiate", unsafe { (symbols.Tensor0StrideCudaUpdateInstantiateV2Handler)() }),
        ("update_type_id", unsafe { (symbols.Tensor0StrideCudaUpdatePreparedTypeId)() }),
        ("update_type_info", unsafe { (symbols.Tensor0StrideCudaUpdatePreparedTypeInfo)().cast_mut() }),
        ("update_f32", unsafe { (symbols.Tensor0StrideCudaUpdateF32V1Handler)() }),
        ("update_f64", unsafe { (symbols.Tensor0StrideCudaUpdateF64V1Handler)() }),
        ("update_c64", unsafe { (symbols.Tensor0StrideCudaUpdateC64V1Handler)() }),
        ("update_c128", unsafe { (symbols.Tensor0StrideCudaUpdateC128V1Handler)() }),
        ("dot_instantiate", unsafe { (symbols.Tensor0StrideCudaDotInstantiateV1Handler)() }),
        ("dot_type_id", unsafe { (symbols.Tensor0StrideCudaDotPreparedTypeId)() }),
        ("dot_type_info", unsafe { (symbols.Tensor0StrideCudaDotPreparedTypeInfo)().cast_mut() }),
        ("dot_f32", unsafe { (symbols.Tensor0StrideCudaDotF32V1Handler)() }),
        ("dot_f64", unsafe { (symbols.Tensor0StrideCudaDotF64V1Handler)() }),
        ("dot_c64", unsafe { (symbols.Tensor0StrideCudaDotC64V1Handler)() }),
        ("dot_c128", unsafe { (symbols.Tensor0StrideCudaDotC128V1Handler)() }),
        ("accumulation_instantiate", unsafe { (symbols.Tensor0StrideCudaAccumulationInstantiateV2Handler)() }),
        ("accumulation_type_id", unsafe { (symbols.Tensor0StrideCudaAccumulationPreparedTypeId)() }),
        ("accumulation_type_info", unsafe { (symbols.Tensor0StrideCudaAccumulationPreparedTypeInfo)().cast_mut() }),
        ("accumulation_f32", unsafe { (symbols.Tensor0StrideCudaAccumulationF32V1Handler)() }),
        ("reduction_instantiate", unsafe { (symbols.Tensor0StrideCudaReductionInstantiateV1Handler)() }),
        ("reduction_type_id", unsafe { (symbols.Tensor0StrideCudaReductionPreparedTypeId)() }),
        ("reduction_type_info", unsafe { (symbols.Tensor0StrideCudaReductionPreparedTypeInfo)().cast_mut() }),
        ("reduction_f32", unsafe { (symbols.Tensor0StrideCudaReductionF32V1Handler)() }),
        ("accumulation_f64", unsafe { (symbols.Tensor0StrideCudaAccumulationF64V1Handler)() }),
        ("reduction_f64", unsafe { (symbols.Tensor0StrideCudaReductionF64V1Handler)() }),
        ("accumulation_c64", unsafe { (symbols.Tensor0StrideCudaAccumulationC64V1Handler)() }),
        ("reduction_c64", unsafe { (symbols.Tensor0StrideCudaReductionC64V1Handler)() }),
        ("accumulation_c128", unsafe { (symbols.Tensor0StrideCudaAccumulationC128V1Handler)() }),
        ("reduction_c128", unsafe { (symbols.Tensor0StrideCudaReductionC128V1Handler)() }),

    ] {
        registration.set_item(name, pointer_capsule(py, handler)?)?;
    }
    Ok(registration.into_any().unbind())
}

macro_rules! cuda_prepared_stats {
    ($name:ident, $created:ident, $destroyed:ident) => {
        #[pyfunction]
        pub fn $name(py: Python<'_>) -> PyResult<Option<(u64, u64)>> {
            if !_stride_cuda_available(py)? {
                return Ok(None);
            }
            let symbols = cuda::symbols(py)?;
            Ok(Some(unsafe { ((symbols.$created)(), (symbols.$destroyed)()) }))
        }
    };
}

cuda_prepared_stats!(
    _stride_cuda_copy_prepared_stats,
    Tensor0StrideCudaCopyPreparedCreatedCount,
    Tensor0StrideCudaCopyPreparedDestroyedCount
);
cuda_prepared_stats!(
    _stride_cuda_update_prepared_stats,
    Tensor0StrideCudaUpdatePreparedCreatedCount,
    Tensor0StrideCudaUpdatePreparedDestroyedCount
);
cuda_prepared_stats!(
    _stride_cuda_dot_prepared_stats,
    Tensor0StrideCudaDotPreparedCreatedCount,
    Tensor0StrideCudaDotPreparedDestroyedCount
);
cuda_prepared_stats!(
    _stride_cuda_accumulation_prepared_stats,
    Tensor0StrideCudaAccumulationPreparedCreatedCount,
    Tensor0StrideCudaAccumulationPreparedDestroyedCount
);
cuda_prepared_stats!(
    _stride_cuda_reduction_prepared_stats,
    Tensor0StrideCudaReductionPreparedCreatedCount,
    Tensor0StrideCudaReductionPreparedDestroyedCount
);

#[pyfunction]
pub fn _stride_ffi_available() -> bool {
    cfg!(tensor0_stride_ffi)
}

#[pyfunction]
pub fn _stride_native_registration(py: Python<'_>) -> PyResult<Py<PyAny>> {
    #[cfg(tensor0_stride_ffi)]
    {
        let registration = PyDict::new(py);
        registration.set_item("instantiate", pointer_capsule(py, unsafe {
            Tensor0StrideInstantiateV1Handler()
        })?)?;
        registration.set_item("type_id", pointer_capsule(py, unsafe {
            Tensor0StridePreparedTypeId()
        })?)?;
        registration.set_item("type_info", pointer_capsule(py, unsafe {
            Tensor0StridePreparedTypeInfo().cast_mut()
        })?)?;
        // Keep each CPU handler's C declaration and Python registration key together.
        macro_rules! cpu_handlers {
            ($($key:literal => $handler:ident,)+) => {{
                unsafe extern "C" {
                    $(fn $handler() -> *mut c_void;)+
                }
                [$(($key, unsafe { $handler() })),+]
            }};
        }
        let handlers = cpu_handlers! {
            "accumulation_instantiate" => Tensor0StrideAccumulationInstantiateV1Handler,
            "accumulation_s32" => Tensor0StrideAccumulationS32V1Handler,
            "accumulation_f32" => Tensor0StrideAccumulationF32V1Handler,
            "accumulation_f16" => Tensor0StrideAccumulationF16V1Handler,
            "accumulation_bf16" => Tensor0StrideAccumulationBF16V1Handler,
            "accumulation_c64" => Tensor0StrideAccumulationC64V1Handler,
            "accumulation_f64" => Tensor0StrideAccumulationF64V1Handler,
            "accumulation_c128" => Tensor0StrideAccumulationC128V1Handler,
            "accumulation_s64" => Tensor0StrideAccumulationS64V1Handler,
            "accumulation_u64" => Tensor0StrideAccumulationU64V1Handler,
            "accumulation_s16" => Tensor0StrideAccumulationS16V1Handler,
            "accumulation_s8" => Tensor0StrideAccumulationS8V1Handler,
            "accumulation_u8" => Tensor0StrideAccumulationU8V1Handler,
            "accumulation_u16" => Tensor0StrideAccumulationU16V1Handler,
            "accumulation_u32" => Tensor0StrideAccumulationU32V1Handler,
            "accumulation_pred" => Tensor0StrideAccumulationPredV1Handler,
            "dot_instantiate" => Tensor0StrideDotInstantiateV1Handler,
            "dot_f32" => Tensor0StrideDotF32V1Handler,
            "dot_pred" => Tensor0StrideDotPredV1Handler,
            "dot_s8" => Tensor0StrideDotS8V1Handler,
            "dot_s16" => Tensor0StrideDotS16V1Handler,
            "dot_s32" => Tensor0StrideDotS32V1Handler,
            "dot_s64" => Tensor0StrideDotS64V1Handler,
            "dot_u8" => Tensor0StrideDotU8V1Handler,
            "dot_u16" => Tensor0StrideDotU16V1Handler,
            "dot_u32" => Tensor0StrideDotU32V1Handler,
            "dot_u64" => Tensor0StrideDotU64V1Handler,
            "dot_f16" => Tensor0StrideDotF16V1Handler,
            "dot_bf16" => Tensor0StrideDotBF16V1Handler,
            "dot_f64" => Tensor0StrideDotF64V1Handler,
            "dot_c64" => Tensor0StrideDotC64V1Handler,
            "dot_c128" => Tensor0StrideDotC128V1Handler,
            "reduction_instantiate" => Tensor0StrideReductionInstantiateV1Handler,
            "reduction_s32" => Tensor0StrideReductionS32V1Handler,
            "reduction_f32" => Tensor0StrideReductionF32V1Handler,
            "reduction_f16" => Tensor0StrideReductionF16V1Handler,
            "reduction_bf16" => Tensor0StrideReductionBF16V1Handler,
            "reduction_c64" => Tensor0StrideReductionC64V1Handler,
            "reduction_f64" => Tensor0StrideReductionF64V1Handler,
            "reduction_c128" => Tensor0StrideReductionC128V1Handler,
            "reduction_s64" => Tensor0StrideReductionS64V1Handler,
            "reduction_u64" => Tensor0StrideReductionU64V1Handler,
            "reduction_s16" => Tensor0StrideReductionS16V1Handler,
            "reduction_s8" => Tensor0StrideReductionS8V1Handler,
            "reduction_u8" => Tensor0StrideReductionU8V1Handler,
            "reduction_u16" => Tensor0StrideReductionU16V1Handler,
            "reduction_u32" => Tensor0StrideReductionU32V1Handler,
            "reduction_pred" => Tensor0StrideReductionPredV1Handler,
            "copy_s32" => Tensor0StrideCopyS32V1Handler,
            "update_s32" => Tensor0StrideUpdateS32V1Handler,
            "copy_f32" => Tensor0StrideCopyF32V1Handler,
            "update_f32" => Tensor0StrideUpdateF32V1Handler,
            "copy_f16" => Tensor0StrideCopyF16V1Handler,
            "update_f16" => Tensor0StrideUpdateF16V1Handler,
            "copy_bf16" => Tensor0StrideCopyBF16V1Handler,
            "update_bf16" => Tensor0StrideUpdateBF16V1Handler,
            "copy_c64" => Tensor0StrideCopyC64V1Handler,
            "update_c64" => Tensor0StrideUpdateC64V1Handler,
            "copy_f64" => Tensor0StrideCopyF64V1Handler,
            "update_f64" => Tensor0StrideUpdateF64V1Handler,
            "copy_c128" => Tensor0StrideCopyC128V1Handler,
            "update_c128" => Tensor0StrideUpdateC128V1Handler,
            "copy_s64" => Tensor0StrideCopyS64V1Handler,
            "update_s64" => Tensor0StrideUpdateS64V1Handler,
            "copy_u64" => Tensor0StrideCopyU64V1Handler,
            "update_u64" => Tensor0StrideUpdateU64V1Handler,
            "copy_s16" => Tensor0StrideCopyS16V1Handler,
            "update_s16" => Tensor0StrideUpdateS16V1Handler,
            "copy_s8" => Tensor0StrideCopyS8V1Handler,
            "update_s8" => Tensor0StrideUpdateS8V1Handler,
            "copy_u8" => Tensor0StrideCopyU8V1Handler,
            "update_u8" => Tensor0StrideUpdateU8V1Handler,
            "copy_u16" => Tensor0StrideCopyU16V1Handler,
            "update_u16" => Tensor0StrideUpdateU16V1Handler,
            "copy_u32" => Tensor0StrideCopyU32V1Handler,
            "update_u32" => Tensor0StrideUpdateU32V1Handler,
            "copy_pred" => Tensor0StrideCopyPredV1Handler,
            "update_pred" => Tensor0StrideUpdatePredV1Handler,
        };
        for (name, handler) in handlers {           registration.set_item(name, pointer_capsule(py, handler)?)?;
        }
        Ok(registration.into_any().unbind())
    }
    #[cfg(not(tensor0_stride_ffi))]
    {
        let _ = py;
        Err(PyRuntimeError::new_err(
            "native CPU stride execution is unavailable",
        ))
    }
}

#[pyfunction]
pub fn _stride_native_prepared_stats() -> Option<(u64, u64)> {
    #[cfg(tensor0_stride_ffi)]
    {
        Some(unsafe {
            (Tensor0StridePreparedCreatedCount(), Tensor0StridePreparedDestroyedCount())
        })
    }
    #[cfg(not(tensor0_stride_ffi))]
    {
        None
    }
}

#[pyfunction]
pub fn _stride_native_worker_limit() -> Option<u64> {
    #[cfg(tensor0_stride_ffi)]
    {
        let limit = unsafe { Tensor0StrideGetWorkerLimit() };
        (limit != u64::MAX).then_some(limit)
    }
    #[cfg(not(tensor0_stride_ffi))]
    {
        None
    }
}

#[pyfunction]
pub fn _set_stride_native_worker_limit(limit: Option<u64>) {
    #[cfg(tensor0_stride_ffi)]
    unsafe {
        Tensor0StrideSetWorkerLimit(limit.unwrap_or(u64::MAX));
    }
    #[cfg(not(tensor0_stride_ffi))]
    {
        let _ = limit;
    }
}

#[pyfunction]
pub fn _stride_ffi_build_versions() -> Option<(String, String)> {
    #[cfg(tensor0_stride_ffi)]
    {
        let jax = unsafe { CStr::from_ptr(Tensor0StrideBuiltJaxVersion()) };
        let jaxlib = unsafe { CStr::from_ptr(Tensor0StrideBuiltJaxlibVersion()) };
        Some((
            jax.to_string_lossy().into_owned(),
            jaxlib.to_string_lossy().into_owned(),
        ))
    }
    #[cfg(not(tensor0_stride_ffi))]
    {
        None
    }
}

/// Encode validated records as a CUDA owner/fiber execution view.
#[pyfunction]
pub fn _stride_pack_owner_fiber(
    py: Python<'_>, operation: &str, words: Vec<i64>,
) -> PyResult<Py<PyTuple>> {
    #[cfg(tensor0_stride_ffi)]
    {
        let operation = match operation {
            "copy" => 0,
            "update" => 1,
            "dot" => 2,
            "accumulation" => 3,
            "reduction" => 4,
            _ => return Err(PyValueError::new_err("unsupported owner/fiber operation")),
        };
        let mut result = PreparedLayoutResult { status: 2, ..Default::default() };
        unsafe {
            Tensor0StridePackOwnerFiber(operation, words.as_ptr(), words.len(),
                (&mut result as *mut PreparedLayoutResult).cast(), receive_prepared_layout);
        }
        if result.status != 0 {
            let message = if result.error.is_empty() {
                "native owner/fiber encoding failed".into()
            } else {
                String::from_utf8_lossy(&result.error).into_owned()
            };
            return Err(if result.status == 1 {
                PyValueError::new_err(message)
            } else {
                PyRuntimeError::new_err(message)
            });
        }
        Ok(PyTuple::new(py, result.words)?.unbind())
    }
    #[cfg(not(tensor0_stride_ffi))]
    {
        let _ = (py, operation, words);
        Err(PyRuntimeError::new_err("native stride owner/fiber encoding is unavailable"))
    }
}

/// Scratch slots per batch for prepared Accumulation or Reduction.
#[pyfunction]
pub fn _stride_sum_scratch_capacity(operation: &str, words: Vec<i64>) -> PyResult<i64> {
    #[cfg(tensor0_stride_ffi)]
    {
        let operation = match operation {
            "accumulation" => 3,
            "reduction" => 4,
            _ => return Err(PyValueError::new_err("unsupported sum scratch operation")),
        };
        let mut result = PreparedLayoutResult { status: 2, ..Default::default() };
        unsafe {
            Tensor0StrideSumScratchCapacity(operation, words.as_ptr(), words.len(),
                (&mut result as *mut PreparedLayoutResult).cast(), receive_prepared_layout);
        }
        if result.status != 0 {
            let message = if result.error.is_empty() {
                "native sum scratch preparation failed".into()
            } else {
                String::from_utf8_lossy(&result.error).into_owned()
            };
            return Err(if result.status == 1 {
                PyValueError::new_err(message)
            } else {
                PyRuntimeError::new_err(message)
            });
        }
        if result.words.len() != 1 {
            return Err(PyRuntimeError::new_err("native sum scratch preparation returned invalid capacity"));
        }
        Ok(result.words[0])
    }
    #[cfg(not(tensor0_stride_ffi))]
    {
        let _ = (operation, words);
        Err(PyRuntimeError::new_err("native sum scratch preparation is unavailable"))
    }
}

/// Scratch slots per batch for a prepared Dot descriptor.
#[pyfunction]
pub fn _stride_dot_scratch_capacity(words: Vec<i64>) -> PyResult<i64> {
    #[cfg(tensor0_stride_ffi)]
    {
        let mut result = PreparedLayoutResult { status: 2, ..Default::default() };
        unsafe {
            Tensor0StrideDotScratchCapacity(words.as_ptr(), words.len(),
                (&mut result as *mut PreparedLayoutResult).cast(), receive_prepared_layout);
        }
        if result.status != 0 {
            let message = if result.error.is_empty() {
                "native dot scratch preparation failed".into()
            } else {
                String::from_utf8_lossy(&result.error).into_owned()
            };
            return Err(if result.status == 1 {
                PyValueError::new_err(message)
            } else {
                PyRuntimeError::new_err(message)
            });
        }
        if result.words.len() != 1 {
            return Err(PyRuntimeError::new_err("native dot scratch preparation returned invalid capacity"));
        }
        Ok(result.words[0])
    }
    #[cfg(not(tensor0_stride_ffi))]
    {
        let _ = words;
        Err(PyRuntimeError::new_err("native dot scratch preparation is unavailable"))
    }
}

pub fn add_stride_functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_stride_encode_layout, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_prepare_layout, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_dot_scratch_capacity, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_sum_scratch_capacity, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_pack_owner_fiber, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_cuda_available, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_cuda_registration, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_cuda_copy_prepared_stats, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_cuda_update_prepared_stats, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_cuda_accumulation_prepared_stats, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_cuda_dot_prepared_stats, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_cuda_reduction_prepared_stats, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_native_worker_limit, module)?)?;
    module.add_function(wrap_pyfunction!(_set_stride_native_worker_limit, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_native_registration, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_native_prepared_stats, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_ffi_available, module)?)?;
    module.add_function(wrap_pyfunction!(_stride_ffi_build_versions, module)?)?;
    Ok(())
}
