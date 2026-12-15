from __future__ import annotations

from .matrix import matrix_svd, _linalg_dtype, _validate_algorithm

from collections.abc import Callable
from typing import Literal

import jax
from jax import Array, lax
from jax.core import Tracer
import jax.numpy as jnp

from .. import _native
from ..structure.spaces import fuse, hom, infimum
from ..tensor._blocks import _matrix_runs, _pack_runs, pack_blocks
from ..tensor._orthogonal import _QR_MAX_BATCHED_BLOCK_SIZE, positive_qr
from ..tensor._tolerances import nonnegative_tolerance
from ..tensor.diagonal import DiagonalTensorMap
from ..tensor.linalg import _is_hermitian_block
from ..tensor.sector_vector import SectorVector
from ..tensor.tensor_map import TensorMap, _require_tensor_map
from .truncation import KeepIndices, NoTruncation, _ensure_strategy, _entries, _find_truncated_indices, _truncation_error


# Orthogonal decompositions


def qr_compact(tensor: TensorMap) -> tuple[TensorMap, TensorMap]:
    """Return the compact blockwise QR factorization of a TensorMap."""
    return _orthogonal_factors(_require_tensor_map(tensor, "qr_compact"), lq=False)


def lq_compact(tensor: TensorMap) -> tuple[TensorMap, TensorMap]:
    """Return the compact blockwise LQ factorization of a TensorMap."""
    return _orthogonal_factors(_require_tensor_map(tensor, "lq_compact"), lq=True)


def _orthogonal_factors(tensor: TensorMap, *, lq: bool) -> tuple[TensorMap, TensorMap]:
    bond = _compact_bond(tensor)
    left, right = [], []
    for block in _matrix_runs(tensor, max_block_size=_QR_MAX_BATCHED_BLOCK_SIZE):
        if lq:
            q, r = positive_qr(jnp.conj(block.mT))
            left.append(jnp.conj(r.mT))
            right.append(jnp.conj(q.mT))
        else:
            q, r = positive_qr(block)
            left.append(q)
            right.append(r)

    dtype = _linalg_dtype(tensor.dtype)
    return (
        TensorMap(hom(tensor.space.codomain, (bond,)), _pack_runs(left, dtype)),
        TensorMap(hom((bond,), tensor.space.domain), _pack_runs(right, dtype)),
    )


def left_orth(
    tensor: TensorMap,
    *,
    alg: Literal["qr", "svd"] | None = None,
    trunc: object | None = None,
) -> tuple[TensorMap, TensorMap]:
    """Return a left-orthogonal factorization of a TensorMap.

    Compact QR is used by default. Supplying a truncation strategy selects SVD,
    which can also be requested explicitly with ``alg="svd"``.
    """
    tensor = _require_tensor_map(tensor, "left_orth")
    selected = "svd" if alg is None and trunc is not None else alg
    if selected is None:
        selected = "qr"
    if selected == "qr":
        if trunc is not None:
            raise ValueError("left_orth() does not support truncation with alg='qr'")
        return qr_compact(tensor)
    if selected == "svd":
        u, s, vh = _orthogonal_svd(tensor, trunc)
        return u, s @ vh
    raise ValueError(f"left_orth() received unknown algorithm {selected!r}")


def right_orth(
    tensor: TensorMap,
    *,
    alg: Literal["lq", "svd"] | None = None,
    trunc: object | None = None,
) -> tuple[TensorMap, TensorMap]:
    """Return a right-orthogonal factorization of a TensorMap.

    Compact LQ is used by default. Supplying a truncation strategy selects SVD,
    which can also be requested explicitly with ``alg="svd"``.
    """
    tensor = _require_tensor_map(tensor, "right_orth")
    selected = "svd" if alg is None and trunc is not None else alg
    if selected is None:
        selected = "lq"
    if selected == "lq":
        if trunc is not None:
            raise ValueError("right_orth() does not support truncation with alg='lq'")
        return lq_compact(tensor)
    if selected == "svd":
        u, s, vh = _orthogonal_svd(tensor, trunc)
        return u @ s, vh
    raise ValueError(f"right_orth() received unknown algorithm {selected!r}")


def _orthogonal_svd(
    tensor: TensorMap,
    trunc: object | None,
) -> tuple[TensorMap, DiagonalTensorMap, TensorMap]:
    if trunc is None:
        return svd_compact(tensor)
    u, s, vh, _error = svd_trunc(tensor, trunc=trunc)
    return u, s, vh


# Hermitian decompositions


def eigh_vals(tensor: TensorMap) -> SectorVector:
    """Return blockwise eigenvalues of a Hermitian TensorMap endomorphism.

    Hermiticity is a numerical precondition and is not checked by this function.
    """
    tensor = _require_endomorphism(tensor, "eigh_vals")
    bond = _eigh_bond(tensor)
    values = [
        jnp.linalg.eigvalsh(block, UPLO="L", symmetrize_input=False)
        for block in _matrix_runs(tensor)
    ]
    dtype = _linalg_dtype(tensor.dtype)
    return SectorVector(bond, _pack_runs(values, jnp.zeros((), dtype=dtype).real.dtype))


def eigh_full(tensor: TensorMap) -> tuple[DiagonalTensorMap, TensorMap]:
    """Return the full blockwise eigendecomposition of a Hermitian endomorphism.

    Hermiticity is a numerical precondition and is not checked by this function.
    """
    return _eigh(_require_endomorphism(tensor, "eigh_full"), None)


def _eigh(tensor: TensorMap, trunc) -> tuple[DiagonalTensorMap, TensorMap]:
    bond = _eigh_bond(tensor)
    values, vectors = [], []
    for block in _matrix_runs(tensor):
        w, v = jnp.linalg.eigh(block, UPLO="L", symmetrize_input=False)
        values.append(w)
        vectors.append(v)

    dtype = _linalg_dtype(tensor.dtype)
    diagonal = DiagonalTensorMap(bond, _pack_runs(values, jnp.finfo(dtype).dtype))
    if trunc is not None:
        spectrum = diagonal.diag()
        selected = _find_truncated_indices(spectrum, trunc, _entries(spectrum))
        keep = {sector: tuple(sorted(indices)) for sector, indices in selected.items()}
        if any(len(keep[sector]) != dim for sector, dim in bond.sectors):
            values, vectors = _select_eigh_runs(values, vectors, bond, keep)
            bond = _truncated_bond(spectrum, keep)
            diagonal = DiagonalTensorMap(bond, _pack_runs(values, diagonal.dtype))

    vector_space = hom(tensor.space.codomain, (bond,))
    return diagonal, TensorMap(vector_space, _pack_runs(vectors, dtype))


def _select_eigh_runs(
    values: list[Array], vectors: list[Array], bond: _native.ElementarySpace, keep: KeepIndices,
) -> tuple[list[Array], list[Array]]:
    sectors = iter(bond.sectors)
    value_parts: list[Array] = []
    vector_parts: list[Array] = []
    for w, v in zip(values, vectors, strict=True):
        for i in range(w.shape[0] if w.ndim == 2 else 1):
            sector, _ = next(sectors)
            if not keep[sector]:
                continue
            indices = _selection(keep[sector])
            # Packing flattens each result, so a singleton batch axis is harmless.
            wi, vi = w, v
            if w.ndim == 2:
                wi = lax.slice_in_dim(w, i, i + 1)
                vi = lax.slice_in_dim(v, i, i + 1)
            value_parts.append(_take_selected(wi, indices, axis=-1))
            vector_parts.append(_take_selected(vi, indices, axis=-1))
    return value_parts, vector_parts


def _truncated_bond(values: SectorVector, keep: KeepIndices) -> _native.ElementarySpace:
    sector_dims = tuple(
        (sector, len(indices))
        for sector, _dim in values.sectors
        if (indices := keep.get(sector, ()))
    )
    return _native.make_space(values.sector_type, sector_dims, False)


def _selection(indices: tuple[int, ...]) -> slice | Array:
    # Only retained sectors reach this point. Preserve custom ranking order.
    start = indices[0]
    if indices == tuple(range(start, start + len(indices))):
        return slice(start, start + len(indices))
    return jnp.asarray(indices, dtype=jnp.int32)


def _take_selected(block: Array, indices: slice | Array, axis: int) -> Array:
    if isinstance(indices, slice):
        return lax.slice_in_dim(block, indices.start, indices.stop, axis=axis)
    return jnp.take(block, indices, axis=axis)


def eigh_trunc(
    tensor: TensorMap,
    *,
    trunc: object | None = None,
) -> tuple[DiagonalTensorMap, TensorMap]:
    """Return a truncated blockwise eigendecomposition of a Hermitian endomorphism.

    Truncation selects eigenvalues by absolute magnitude while preserving their
    signs and JAX's ascending order within each sector. Hermiticity is a
    numerical precondition and is not checked by this function.
    """
    tensor = _require_endomorphism(tensor, "eigh_trunc")
    if trunc is None or isinstance(trunc, NoTruncation):
        return _eigh(tensor, None)
    return _eigh(tensor, _ensure_strategy(trunc))


def is_hermitian(
    tensor: TensorMap,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> Array:
    """Return whether every block of a TensorMap endomorphism is Hermitian."""
    tensor = _require_endomorphism(tensor, "is_hermitian")
    if not isinstance(atol, Tracer):
        atol = nonnegative_tolerance(atol, "atol")
    if not isinstance(rtol, Tracer):
        rtol = nonnegative_tolerance(rtol, "rtol")

    result = jnp.asarray(True)
    for _coupled, block in tensor.blocks():
        result = jnp.logical_and(
            result,
            _is_hermitian_block(block, atol, rtol),
        )
    return result


def _eigh_bond(tensor: TensorMap) -> _native.ElementarySpace:
    return fuse(tensor.space.domain)


def _require_endomorphism(tensor: object, function_name: str) -> TensorMap:
    tensor_map = _require_tensor_map(tensor, function_name)
    if tensor_map.space.codomain != tensor_map.space.domain:
        raise ValueError(
            f"{function_name}() requires an endomorphism with equal codomain "
            "and domain spaces",
        )
    return tensor_map


# Singular value decompositions


def svd_vals(tensor: TensorMap, *, algorithm=None) -> SectorVector:
    """Sector singular values with an optional backend algorithm name. See docs/usage.md#algorithm-selection-and-custom-matrix-rules for the contract."""
    _validate_algorithm(algorithm, allow_callable=False)
    values, _ = _svd_vals(_require_tensor_map(tensor, "svd_vals"), algorithm)
    return values


def _svd_vals(tensor: TensorMap, algorithm) -> tuple[SectorVector, int]:
    largest = 0
    sector_ranks: list[tuple[tuple[int, ...], int]] = []
    s_parts: list[Array] = []

    for coupled, block in tensor.blocks():
        largest = max(largest, *block.shape)
        s_block = matrix_svd(block, compute_uv=False, algorithm=algorithm)
        rank = int(s_block.shape[0])
        if rank > 0:
            sector_ranks.append((coupled, rank))
            s_parts.append(s_block)

    bond = _compact_bond(tensor)
    _check_svd_sector_ranks(bond, sector_ranks, "svd_vals")
    return SectorVector(bond, _pack_runs(s_parts, jnp.finfo(_linalg_dtype(tensor.dtype)).dtype)), largest


def _compact_svd_block(
    block: Array, algorithm: str | Callable[[Array], tuple[Array, Array, Array]] | None,
) -> tuple[Array, Array, Array]:
    if not callable(algorithm):
        return matrix_svd(block, algorithm=algorithm)

    block = block.astype(_linalg_dtype(block.dtype))
    u_block, s_block, vh_block = algorithm(block)
    rank = min(block.shape)
    if (u_block.shape != (block.shape[0], rank)
            or s_block.shape != (rank,)
            or vh_block.shape != (rank, block.shape[1])):
        raise ValueError('compact SVD callable returned invalid shapes')
    if (u_block.dtype != block.dtype or vh_block.dtype != block.dtype
            or s_block.dtype != block.real.dtype):
        raise TypeError('compact SVD callable must preserve matrix and real singular-value dtypes')
    return u_block, s_block, vh_block


def svd_compact(tensor: TensorMap, *, algorithm=None) -> tuple[TensorMap, DiagonalTensorMap, TensorMap]:
    """Compact sector SVD; algorithm may be a compact matrix callable. See docs/usage.md#algorithm-selection-and-custom-matrix-rules for the contract."""
    u_parts, _, vh_parts, s = _compact_svd_parts(tensor, algorithm)
    return _pack_compact_svd(tensor, u_parts, s, vh_parts)


def _compact_svd_parts(
    tensor: TensorMap, algorithm,
) -> tuple[list[Array], list[Array], list[Array], DiagonalTensorMap]:
    _validate_algorithm(algorithm, allow_callable=True)
    tensor = _require_tensor_map(tensor, "svd_compact")

    sector_ranks: list[tuple[tuple[int, ...], int]] = []
    u_parts: list[Array] = []
    s_parts: list[Array] = []
    vh_parts: list[Array] = []
    tensor_dtype = _linalg_dtype(tensor.dtype)

    for coupled, block in tensor.blocks():
        u_block, s_block, vh_block = _compact_svd_block(block, algorithm)
        rank = int(s_block.shape[0])
        if rank > 0:
            sector_ranks.append((coupled, rank))
            u_parts.append(u_block)
            s_parts.append(s_block)
            vh_parts.append(vh_block)

    bond = _compact_bond(tensor)
    # The rank check also verifies the packing order for all three factors.
    _check_svd_sector_ranks(bond, sector_ranks, "svd_compact")
    s = DiagonalTensorMap(bond, _pack_runs(s_parts, jnp.finfo(tensor_dtype).dtype))
    return u_parts, s_parts, vh_parts, s


def _pack_compact_svd(
    tensor: TensorMap, u_parts: list[Array], s: DiagonalTensorMap, vh_parts: list[Array],
) -> tuple[TensorMap, DiagonalTensorMap, TensorMap]:
    bond = s.index_space
    tensor_dtype = _linalg_dtype(tensor.dtype)
    u_space = hom(tensor.space.codomain, (bond,))
    vh_space = hom((bond,), tensor.space.domain)
    return (
        TensorMap(u_space, jnp.asarray(_pack_runs(u_parts, tensor_dtype), dtype=tensor_dtype)),
        s,
        TensorMap(vh_space, jnp.asarray(_pack_runs(vh_parts, tensor_dtype), dtype=tensor_dtype)),
    )


def svd_full(tensor: TensorMap, *, algorithm=None) -> tuple[TensorMap, TensorMap, TensorMap]:
    """Full sector SVD with an optional backend algorithm name. See docs/usage.md#algorithm-selection-and-custom-matrix-rules for the contract."""
    _validate_algorithm(algorithm, allow_callable=False)
    tensor = _require_tensor_map(tensor, "svd_full")

    u_blocks, s_blocks, vh_blocks, tensor_dtype, singular_dtype = _full_svd_blocks(
        tensor, algorithm=algorithm
    )
    fused_codomain = fuse(tensor.space.codomain)
    fused_domain = fuse(tensor.space.domain)
    u_space = hom(tensor.space.codomain, (fused_codomain,))
    s_space = hom((fused_codomain,), (fused_domain,))
    vh_space = hom((fused_domain,), tensor.space.domain)

    # S has no block in a one-sided sector, but the full bases must be unitary.
    for factor, blocks in ((fused_codomain, u_blocks), (fused_domain, vh_blocks)):
        for sector, size in factor.sectors:
            if sector not in blocks:
                blocks[sector] = jnp.eye(size, dtype=tensor_dtype)

    return (
        TensorMap(
            u_space,
            pack_blocks(u_space, u_blocks, dtype=tensor_dtype),
        ),
        TensorMap(
            s_space,
            pack_blocks(s_space, s_blocks, dtype=singular_dtype),
        ),
        TensorMap(
            vh_space,
            pack_blocks(vh_space, vh_blocks, dtype=tensor_dtype),
        ),
    )


def rank(
    tensor: TensorMap,
    *,
    atol: float = 0.0,
    rtol: float | None = None,
) -> Array:
    tensor = _require_tensor_map(tensor, "rank")
    atol_value = nonnegative_tolerance(atol, "atol")
    rtol_value = None if rtol is None else nonnegative_tolerance(rtol, "rtol")
    values, largest = _svd_vals(tensor, None)
    cutoff = _rank_cutoff(largest, values, atol_value, rtol_value)
    weighted_blocks = [
        (values.sector_type.quantum_dim(sector), block) for sector, block in values.blocks()
    ]
    bound = sum(weight * block.size for weight, block in weighted_blocks)
    dtype = jnp.int32
    if bound > jnp.iinfo(jnp.int32).max:
        if bound > jnp.iinfo(jnp.int64).max:
            raise OverflowError("rank upper bound exceeds int64")
        if not jax.enable_x64.value:
            raise OverflowError("rank upper bound exceeds int32; enable JAX x64")
        dtype = jnp.int64
    total = jnp.asarray(0, dtype=dtype)
    for weight, block in weighted_blocks:
        total = total + weight * jnp.sum(block > cutoff, dtype=dtype)
    return total


def cond(tensor: TensorMap, p: float | None = 2) -> Array:
    """Return the largest-to-smallest ratio over the compact sector spectra.

    An empty spectrum or a zero minimum gives infinity. Structural zeros
    absent from svd_vals are not counted, so a finite ratio does not imply
    that the full map has maximal rank.
    """
    tensor = _require_tensor_map(tensor, "cond")
    if not _is_two_norm(p):
        raise NotImplementedError("cond() currently supports only p=2 or p=None")

    values = svd_vals(tensor)
    data = values.storage.data
    if data.size == 0:
        return jnp.asarray(jnp.inf, dtype=data.dtype)

    largest = jnp.max(data)
    smallest = jnp.min(data)
    return jnp.where(
        smallest == 0,
        jnp.asarray(jnp.inf, dtype=data.dtype),
        largest / smallest,
    )


def svd_trunc(
    tensor: TensorMap,
    *,
    trunc: object | None = None,
    algorithm=None,
) -> tuple[TensorMap, DiagonalTensorMap, TensorMap, Array]:
    if trunc is not None:
        trunc = _ensure_strategy(trunc)
    if trunc is None or isinstance(trunc, NoTruncation):
        u, s, vh = svd_compact(tensor, algorithm=algorithm)
        return u, s, vh, jnp.zeros((), dtype=s.dtype)

    # Only the spectrum needs packing before the retained indices are known.
    u_parts, s_parts, vh_parts, s = _compact_svd_parts(tensor, algorithm)
    values = s.diag()
    entries = _entries(values)
    keep = _find_truncated_indices(values, trunc, entries)
    error = _truncation_error(values, keep, entries)

    # A custom ranking can permute even a full spectrum.
    sectors = s.index_space.sectors
    if all(keep[sector] == tuple(range(dim)) for sector, dim in sectors):
        return (*_pack_compact_svd(tensor, u_parts, s, vh_parts), error)

    left: list[Array] = []
    spectrum: list[Array] = []
    right: list[Array] = []
    for (sector, _), u_block, s_block, vh_block in zip(
        sectors, u_parts, s_parts, vh_parts, strict=True,
    ):
        if not keep[sector]:
            continue
        indices = _selection(keep[sector])
        left.append(_take_selected(u_block, indices, axis=1))
        spectrum.append(_take_selected(s_block, indices, axis=0))
        right.append(_take_selected(vh_block, indices, axis=0))

    bond = _truncated_bond(values, keep)
    diagonal = DiagonalTensorMap(bond, _pack_runs(spectrum, s.dtype))
    return (*_pack_compact_svd(tensor, left, diagonal, right), error)


def _compact_bond(tensor: TensorMap) -> _native.ElementarySpace:
    return infimum(
        fuse(tensor.space.codomain),
        fuse(tensor.space.domain),
    )


def _full_svd_blocks(
    tensor: TensorMap, *, algorithm=None,
) -> tuple[
    dict[tuple[int, ...], Array],
    dict[tuple[int, ...], Array],
    dict[tuple[int, ...], Array],
    jnp.dtype,
    jnp.dtype,
]:
    u_blocks: dict[tuple[int, ...], Array] = {}
    s_blocks: dict[tuple[int, ...], Array] = {}
    vh_blocks: dict[tuple[int, ...], Array] = {}
    tensor_dtype = _linalg_dtype(tensor.dtype)
    singular_dtype = jnp.real(jnp.zeros((), dtype=tensor_dtype)).dtype

    for coupled, block in tensor.blocks():
        u_block, s_values, vh_block = matrix_svd(block, full_matrices=True, algorithm=algorithm)
        singular_dtype = s_values.dtype
        u_blocks[coupled] = u_block
        s_blocks[coupled] = _diagonal_block(block.shape[0], block.shape[1], s_values)
        vh_blocks[coupled] = vh_block

    return u_blocks, s_blocks, vh_blocks, tensor_dtype, singular_dtype


def _diagonal_block(row_dim: int, col_dim: int, values: Array) -> Array:
    block = jnp.zeros((row_dim, col_dim), dtype=values.dtype)
    indices = jnp.arange(values.shape[0])
    return block.at[indices, indices].set(values)


def _rank_cutoff(
    largest: int,
    values: SectorVector,
    atol: float,
    rtol: float | None,
) -> Array:
    data = values.storage.data
    if data.size == 0:
        return jnp.asarray(atol, dtype=data.dtype)

    singular_dtype = data.dtype
    default_rtol = largest * jnp.finfo(singular_dtype).eps
    rtol_value = default_rtol if rtol is None else rtol
    return jnp.maximum(
        jnp.asarray(atol, dtype=singular_dtype),
        jnp.asarray(rtol_value, dtype=singular_dtype) * jnp.max(data),
    )


def _is_two_norm(p: float | None) -> bool:
    if p is None:
        return True
    if isinstance(p, bool):
        return False
    try:
        return float(p) == 2.0
    except (TypeError, ValueError):
        return False


def _check_svd_sector_ranks(
    bond: _native.ElementarySpace,
    sector_ranks: list[tuple[tuple[int, ...], int]],
    function_name: str,
) -> None:
    actual = tuple(sector_ranks)
    expected = bond.sectors
    if actual != expected:
        raise ValueError(
            f"{function_name}() block ranks do not match fused infimum bond space: "
            f"expected {expected}, got {actual}",
        )
