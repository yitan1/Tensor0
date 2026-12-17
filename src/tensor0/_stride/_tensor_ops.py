"""Packed tensor transforms and trace with separate layout and coefficients."""

from collections.abc import Iterable
from itertools import chain
from math import prod
from operator import attrgetter

import jax
from jax import Array, core
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from .. import _native
from ._dtype import normalize_coefficient
from ._jax import accumulation_p, copy_p, reduction_p, update_p
from ._layout import AffineRecord, contiguous_strides


def _strided_affine_transform(
    source: Array, *,
    source_subblocks: tuple[_native.SubblockStructure, ...],
    destination_subblocks: tuple[_native.SubblockStructure, ...],
    entries: Iterable[tuple[int, int, object]], permutation: tuple[int, ...],
    output_size: int, result_dtype: DTypeLike, shape_error: str,
    source_subblocks_partitioned: bool = False,
    typed_scalars: bool = False,
) -> Array:
    """Transform packed subblocks into fresh storage, preserving storage batches.

    Producers supply injective, mutually disjoint destination subblocks;
    unselected storage stays zero and repeated source reads are allowed. Set
    source_subblocks_partitioned only for injective, mutually disjoint source
    subblocks; only unique selections then prove disjoint transpose writes.
    Native checks address safety, not cross-record uniqueness. Coefficients are scalars
    shared across batches, normalized against source dtype without serialization.
    With typed_scalars, the caller supplies strong scalars in the source dtype.
    With disjoint outputs and no coefficients, Copy preserves identity bits. Otherwise accumulation
    starts each sum at zero and binds None/zero/one/general scaling per record.
    Its mixed arithmetic and writeback rules apply, not legacy staged casts or
    bitwise copy semantics. Source AD supports same-kind floating/complex casts
    and F16/BF16/F32/F64/C64/C128 real/complex crossings. Coefficient AD requires
    F16/BF16/F32/F64/C64/C128 differentiated operands, including real/complex crossings.
    """
    if not isinstance(source, (Array, core.Tracer)):
        raise TypeError("affine transform source must be a JAX Array or Tracer")
    if source.ndim == 0:
        raise ValueError("affine transform source requires a storage dimension")
    if permutation and (any(type(axis) is not int for axis in permutation)
                        or sorted(permutation) != list(range(len(permutation)))):
        raise ValueError("affine transform permutation must contain each source axis once")
    records = []
    source_indices = set()
    sources_disjoint = source_subblocks_partitioned
    destination_indices = set()
    outputs_disjoint = True
    weighted = False
    coefficients = []
    coefficient_records = []
    for record_index, (source_index, destination_index, coefficient) in enumerate(entries):
        if (type(source_index) is not int or not 0 <= source_index < len(source_subblocks)
                or type(destination_index) is not int
                or not 0 <= destination_index < len(destination_subblocks)):
            raise ValueError("affine transform subblock index is out of bounds")
        source_subblock = source_subblocks[source_index]
        destination_subblock = destination_subblocks[destination_index]
        if sources_disjoint:
            sources_disjoint = source_index not in source_indices
            source_indices.add(source_index)
        # Destination subblocks partition the producer's layout. Repeated
        # selections remain legal weighted sums, but cannot run independently.
        if destination_index in destination_indices:
            outputs_disjoint = False
        destination_indices.add(destination_index)
        logical_shape = tuple(source_subblock.sizes)
        source_strides = tuple(source_subblock.strides)
        if permutation:
            if len(permutation) != len(logical_shape) or len(source_strides) != len(logical_shape):
                raise ValueError("affine transform permutation must match source subblock rank")
            logical_shape = tuple(logical_shape[axis] for axis in permutation)
            source_strides = tuple(source_strides[axis] for axis in permutation)
        if logical_shape != tuple(destination_subblock.sizes):
            raise ValueError(shape_error)
        records.append(AffineRecord(
            logical_shape, source_strides, source_subblock.offset,
            tuple(destination_subblock.strides), destination_subblock.offset,
        ))
        if coefficient is not None:
            # A static structural +1 needs no operand, but it is still an
            # accumulation: Copy would preserve negative zero instead.
            weighted = True
            if type(coefficient) is float and coefficient == 1.0:
                continue
            if not typed_scalars:
                coefficient = normalize_coefficient(source.dtype, coefficient)
                if coefficient.ndim != 0:
                    raise ValueError("affine transform coefficients must be scalars shared across storage batches")
            coefficients.append(coefficient)
            coefficient_records.append(record_index)
    parameters = dict(records=tuple(records), output_size=output_size,
                      dtype=jax.dtypes.canonicalize_dtype(result_dtype))
    if outputs_disjoint and not weighted:
        return copy_p.bind(source, **parameters)
    return accumulation_p.bind(
        source, *coefficients, coefficient_records=tuple(coefficient_records),
        outputs_disjoint=outputs_disjoint, sources_disjoint=sources_disjoint, **parameters,
    )


def _structural_entries(entries, result_dtype):
    """Bind exact signs from static fusion metadata, not user coefficients."""
    dtype = jnp.dtype(result_dtype)
    if dtype.kind not in "biu":
        return entries, result_dtype
    # A floating -1 rounds large integers before negation. A weak integer
    # instead wraps against unsigned storage, so use a strong signed scalar.
    records = tuple(entries)
    if not any(factor == -1 for _, _, factor in records):
        return records, dtype
    signed = jnp.result_type(dtype, jnp.int8)
    if dtype.kind == "u" and (signed.kind != "i" or signed.itemsize <= dtype.itemsize):
        raise TypeError(f"negative structural signs require a wider signed dtype for {dtype}")
    return ((src, dst, np.int8(-1) if factor == -1 else factor)
            for src, dst, factor in records), signed


def _strided_tree_transform(
    source: Array, *, source_layout: _native.DegeneracyStructure,
    destination_layout: _native.DegeneracyStructure, result_dtype: DTypeLike,
    permutation: tuple[int, ...], transformer: _native.TreeTransformer,
) -> Array:
    """Execute a tree transform through affine or grouped packed operations.

    Transformer entries provide subblock indices and separate coefficients.
    Metadata producers guarantee complete, disjoint destination writes. Numeric
    behavior and AD follow the selected adapter. Neither path falls back to the
    old backend.
    """
    if transformer.kind == "abelian":
        entries, result_dtype = _structural_entries(
            ((entry.src, entry.dst, entry.coeff) for entry in transformer.abelian_data), result_dtype,
        )
        return _strided_affine_transform(
            source, source_subblocks=source_layout.subblockstructure,
            destination_subblocks=destination_layout.subblockstructure,
            entries=entries,
            permutation=permutation, output_size=destination_layout.total_dim,
            result_dtype=result_dtype,
            shape_error="Abelian tree transform subblock shapes are inconsistent",
            source_subblocks_partitioned=isinstance(source_layout, _native.DegeneracyStructure),
        )
    if transformer.kind == "generic":
        return _strided_grouped_transform(
            source, source_layout, destination_layout, result_dtype, permutation,
            transformer.generic_data,
        )
    raise ValueError(f"unsupported tree transformer kind {transformer.kind!r}")


def _grouped_indices(buckets, source_subblocks, destination_subblocks, permutation):
    """Build arena-order indices only for small, independently addressed blocks."""
    # Each int32 table must fit the three fixed int64 words per affine record.
    inputs = outputs = packed = unpacked = 0
    for (rows, cols, size), entries in buckets.items():
        if not size:
            return None
        inputs += len(entries) * cols
        outputs += len(entries) * rows
        packed += len(entries) * cols * size
        unpacked += len(entries) * rows * size
    if not (0 < packed <= 6 * inputs and 0 < unpacked <= 6 * outputs):
        return None
    if sorted(permutation) != list(range(len(permutation))):
        return None

    # Native subblocks partition each storage. Never promise unique indices
    # for repeated selections, including across different matrix buckets.
    groups = chain.from_iterable(buckets.values())
    if len({i for group in groups for i in group.src_indices}) != inputs:
        return None
    groups = chain.from_iterable(buckets.values())
    if len({i for group in groups for i in group.dst_indices}) != outputs:
        return None

    def fill(view, block):
        if view.shape != block.sizes:
            raise ValueError("generic tree transform subblock shapes are inconsistent")
        view.fill(block.offset)
        for axis, extent in enumerate(view.shape):
            if extent > 1:
                view.swapaxes(axis, -1)[...] += np.arange(extent, dtype=np.int32) * block.strides[axis]

    pack = np.empty(packed, dtype=np.int32)
    unpack = np.empty(unpacked, dtype=np.int32)
    src = dst = 0
    for (_, _, size), entries in buckets.items():
        for group in entries:
            shape = source_subblocks[group.src_indices[0]].sizes
            for i in group.src_indices:
                fill(pack[src:src + size].reshape(shape), source_subblocks[i])
                src += size
            for i in group.dst_indices:
                fill(unpack[dst:dst + size].reshape(shape).transpose(permutation), destination_subblocks[i])
                dst += size
    return pack, unpack


def _strided_grouped_transform(
    source: Array, source_layout: _native.DegeneracyStructure,
    destination_layout: _native.DegeneracyStructure, result_dtype: DTypeLike,
    permutation: tuple[int, ...], data: tuple[_native.GenericTransformData, ...],
) -> Array:
    """Map scalar groups directly and pack only multi-tree matrix groups.

    Scalar coefficients retain the caller's result dtype and use affine
    zero/one/general binding without preconverting source values. Multi-tree
    pack converts inputs before matrix multiplication. Equal matrix shapes
    and block sizes share a batch in the temporary arena only. Producers guarantee
    valid group metadata and complete disjoint output selections. Both paths
    support same-kind floating/complex source AD and F16/BF16/F32/F64/C64/C128 real/complex
    crossings, using their own conversion contracts rather than matching each
    other's rounding steps.
    """
    result_dtype = jax.dtypes.canonicalize_dtype(result_dtype)
    source_subblocks = source_layout.subblockstructure
    destination_subblocks = destination_layout.subblockstructure
    pack_records = []
    unpack_records = []
    buckets: dict[tuple[int, int, int], list[_native.GenericTransformData]] = {}
    direct_entries = []
    # Bind static NumPy scalars directly instead of dispatching a JAX conversion per group.
    typed_scalars = source.dtype == result_dtype and all(
        isinstance(entry, _native.GenericTransformData) for entry in data
    )
    convert = np.asarray if typed_scalars else jnp.asarray
    for entry in data:
        rows, cols = entry.transform.shape
        if rows == cols == 1:
            factor = convert(entry.transform.reshape(()), dtype=result_dtype)
            direct_entries.append((entry.src_indices[0], entry.dst_indices[0], factor))
            continue
        size = prod(source_subblocks[entry.src_indices[0]].sizes)
        buckets.setdefault((rows, cols, size), []).append(entry)

    indices = None
    if (buckets and direct_entries and typed_scalars
            and source.dtype in (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128)
            and jax.typeof(source).sharding.mesh.empty
            and isinstance(source_layout, _native.DegeneracyStructure)
            and isinstance(destination_layout, _native.DegeneracyStructure)
            and source.shape[-1] == source_layout.total_dim
            and max(source_layout.total_dim, destination_layout.total_dim) <= np.iinfo(np.int32).max):
        indices = _grouped_indices(buckets, source_subblocks, destination_subblocks, permutation)

    # Assign both offsets in bucket order. Unpack still targets the original subblocks.
    pack_offset = 0
    unpack_offset = 0
    # Unique native subblocks have disjoint reads. Unpack reads consecutive
    # arena slices, with only a permutation of axes inside each slice.
    packed_indices = set()
    pack_disjoint = isinstance(source_layout, _native.DegeneracyStructure)
    unpack_disjoint = sorted(permutation) == list(range(len(permutation)))
    if indices is None:
        for entry in chain.from_iterable(buckets.values()):
            source_sizes = tuple(source_subblocks[entry.src_indices[0]].sizes)
            block_size = prod(source_sizes)
            source_contiguous_strides = contiguous_strides(source_sizes)
            for source_index in entry.src_indices:
                if pack_disjoint:
                    pack_disjoint = 0 <= source_index < len(source_subblocks) and source_index not in packed_indices
                    packed_indices.add(source_index)
                subblock = source_subblocks[source_index]
                if tuple(subblock.sizes) != source_sizes:
                    raise ValueError("generic tree transform source subblock shapes are inconsistent")
                # A single element needs only its offsets, including in the transpose.
                if block_size == 1:
                    pack_records.append(AffineRecord((), (), subblock.offset, (), pack_offset))
                else:
                    pack_records.append(AffineRecord(
                        source_sizes, tuple(subblock.strides), subblock.offset,
                        source_contiguous_strides, pack_offset,
                    ))
                pack_offset += block_size

            unpack_disjoint &= len(permutation) == len(source_sizes)
            logical_shape = tuple(source_sizes[index] for index in permutation)
            permuted_strides = tuple(source_contiguous_strides[index] for index in permutation)
            for destination_index in entry.dst_indices:
                subblock = destination_subblocks[destination_index]
                if tuple(subblock.sizes) != logical_shape:
                    raise ValueError("generic tree transform destination subblock shapes are inconsistent")
                if block_size == 1:
                    unpack_records.append(AffineRecord((), (), unpack_offset, (), subblock.offset))
                else:
                    unpack_records.append(AffineRecord(
                        logical_shape, permuted_strides, unpack_offset,
                        tuple(subblock.strides), subblock.offset,
                    ))
                unpack_offset += block_size

        # The arena addresses are fixed. Visit independent records in tensor storage order.
        if pack_disjoint:
            pack_records.sort(key=attrgetter("source_offset"))
        if unpack_disjoint and isinstance(destination_layout, _native.DegeneracyStructure):
            unpack_records.sort(key=attrgetter("destination_offset"))

    result = None
    if direct_entries:
        result = _strided_affine_transform(
            source, source_subblocks=source_subblocks, destination_subblocks=destination_subblocks,
            entries=direct_entries, permutation=permutation, typed_scalars=typed_scalars,
            output_size=destination_layout.total_dim, result_dtype=result_dtype,
            shape_error="generic tree transform destination subblock shapes are inconsistent",
            source_subblocks_partitioned=isinstance(source_layout, _native.DegeneracyStructure),
        )
        if not buckets:
            return result

    if indices is not None:
        packed = jnp.take(source, jnp.asarray(indices[0]), axis=-1, mode="clip", unique_indices=True)
    else:
        packed = copy_p.bind(source, records=tuple(pack_records), output_size=pack_offset,
                             dtype=result_dtype, sources_disjoint=pack_disjoint)
    batch_shape = packed.shape[:-1]
    # Avoid reduced-precision drift in basis changes unless the caller chose a policy.
    precision = jax.lax.Precision.HIGHEST if jax.default_matmul_precision.value is None else None
    pieces = []
    start = 0
    for (rows, cols, size), entries in buckets.items():
        count = len(entries)
        stop = start + count * cols * size
        source_rows = packed[..., start:stop].reshape((*batch_shape, count, cols, size))
        # Stack static native matrices before tracing, not as separate JAX constants.
        matrices = jnp.asarray(np.stack([entry.transform for entry in entries]), dtype=result_dtype)
        product = jnp.matmul(matrices, source_rows, precision=precision)
        pieces.append(product.reshape((*batch_shape, count * rows * size)))
        start = stop
    arena = jnp.concatenate(pieces, axis=-1) if pieces else jnp.zeros((*batch_shape, 0), dtype=result_dtype)
    if result is not None:
        if indices is not None:
            return result.at[..., jnp.asarray(indices[1])].set(arena, unique_indices=True)
        # Keep structural coefficients literal through tracing and transposition.
        return update_p.bind(arena, result, np.int32(1), np.int32(0),
                             records=tuple(unpack_records), sources_disjoint=unpack_disjoint)
    return copy_p.bind(
        arena, records=tuple(unpack_records), output_size=destination_layout.total_dim, dtype=result_dtype,
        sources_disjoint=unpack_disjoint,
    )


def _strided_tensortrace(
    source: Array, *, destination_size: int,
    source_subblocks: tuple[_native.SubblockStructure, ...],
    destination_subblocks: tuple[_native.SubblockStructure, ...],
    entries: Iterable[tuple[int, int, object]], result_dtype: DTypeLike,
    permutation: tuple[int, ...], num_open_out: int, num_open_in: int, trace_count: int,
) -> Array:
    """Submit packed trace contributions through one native reduction call.

    Paired-axis strides are added as in the old trace producer. Layout bytes and
    scalar coefficient operands remain separate; None and one omit scaling,
    while zero skips the contribution. Weak coefficients use source-based JAX resolution.
    Native mixed arithmetic and cross-record writeback, not legacy preconversion
    or record-local partial sums, define the numerical contract. Source AD supports
    same-kind floating/complex changes and F16/BF16/F32/F64/C64/C128 real/complex crossings.
    Coefficient AD requires F16/BF16/F32/F64/C64/C128 results and differentiated
    coefficients; fixed source storage may also be integer/bool. Fixed coefficients
    retain their dtypes. Conjugation and production routing are not introduced
    by this adapter.
    """
    if not isinstance(source, (Array, core.Tracer)):
        raise TypeError("trace source must be a JAX Array or Tracer")
    if source.ndim == 0:
        raise ValueError("trace source requires a storage dimension")
    counts = (num_open_out, num_open_in, trace_count)
    if any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("trace axis counts must be nonnegative integers")
    rank = num_open_out + num_open_in + 2 * trace_count
    if permutation and (any(type(axis) is not int for axis in permutation)
                        or sorted(permutation) != list(range(rank))):
        raise ValueError("trace permutation must contain each source axis once")
    open_rank = num_open_out + num_open_in
    domain_open_start = num_open_out + trace_count
    trace_output_start = domain_open_start + num_open_in
    open_axes = (*range(num_open_out), *range(domain_open_start, trace_output_start))
    records = []
    output_shapes = []
    reduction_axes = []
    coefficients = []
    coefficient_records = []
    for record_index, (source_index, destination_index, coefficient) in enumerate(entries):
        if (type(source_index) is not int or not 0 <= source_index < len(source_subblocks)
                or type(destination_index) is not int
                or not 0 <= destination_index < len(destination_subblocks)):
            raise ValueError("trace subblock index is out of bounds")
        source_subblock = source_subblocks[source_index]
        destination_subblock = destination_subblocks[destination_index]
        source_sizes = tuple(source_subblock.sizes)
        source_strides = tuple(source_subblock.strides)
        if len(source_sizes) != rank or len(source_strides) != rank:
            raise ValueError("trace source subblock rank is inconsistent")
        if permutation:
            source_sizes = tuple(source_sizes[axis] for axis in permutation)
            source_strides = tuple(source_strides[axis] for axis in permutation)
        logical_shape = tuple(source_sizes[axis] for axis in open_axes)
        logical_source_strides = tuple(source_strides[axis] for axis in open_axes)
        for trace_index in range(trace_count):
            left_axis = num_open_out + trace_index
            right_axis = trace_output_start + trace_index
            if source_sizes[left_axis] != source_sizes[right_axis]:
                raise ValueError("trace source subblock axes have inconsistent sizes")
            logical_shape += (source_sizes[left_axis],)
            logical_source_strides += (source_strides[left_axis] + source_strides[right_axis],)
        destination_sizes = tuple(destination_subblock.sizes)
        if logical_shape[:open_rank] != destination_sizes:
            raise ValueError("trace destination subblock shape is inconsistent")
        records.append(AffineRecord(
            logical_shape, logical_source_strides, source_subblock.offset,
            tuple(destination_subblock.strides) + (1,) * trace_count,
            destination_subblock.offset,
        ))
        output_shapes.append(destination_sizes + (1,) * trace_count)
        reduction_axes.append((False,) * open_rank + (True,) * trace_count)
        if coefficient is not None:
            factor = normalize_coefficient(source.dtype, coefficient)
            if factor.ndim != 0:
                raise ValueError("trace coefficients must be scalars shared across storage batches")
            coefficients.append(factor)
            coefficient_records.append(record_index)
    return reduction_p.bind(
        source, *coefficients, coefficient_records=tuple(coefficient_records),
        records=tuple(records), output_shapes=tuple(output_shapes), reduction_axes=tuple(reduction_axes),
        output_size=destination_size, dtype=jax.dtypes.canonicalize_dtype(result_dtype),
    )
