from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from itertools import groupby
import math
from typing import TYPE_CHECKING, Any

from jax import Array
import jax.numpy as jnp
from jax.typing import DTypeLike

from .. import _native
from ..structure.layout import _blockstructure_items, _find_blockstructure, get_degeneracystructure
from ..structure.sector_dict import SectorDict
from ..structure.spaces import storage_dim
from .storage import _require_jax_storage_data

if TYPE_CHECKING:
    from .tensor_map import TensorMap


def _matrix_runs(tensor: TensorMap, *, max_block_size: int | None = None) -> Iterator[Array]:
    """Batch contiguous equal shapes in canonical sector order, without a gather."""
    if tensor.space.sector_spec == _native.Trivial:
        for _, block in tensor.blocks():
            yield block
        return

    data = _require_jax_storage_data(tensor.storage.data, "blocks()")
    blocks = get_degeneracystructure(tensor.space).blockstructure
    for shape, group in groupby(blocks, key=lambda b: (b.row_dim, b.col_dim)):
        if max_block_size is not None and shape[0] * shape[1] > max_block_size:
            for block in group:
                yield data[block.start : block.stop].reshape(shape)
            continue
        run = list(group)
        batch = (len(run),) if len(run) > 1 else ()
        yield data[run[0].start : run[-1].stop].reshape((*batch, *shape))


def _pack_runs(parts: list[Array], empty_dtype: jnp.dtype) -> Array:
    """Flatten run results in canonical sector order without a sector lookup."""
    if not parts:
        return jnp.zeros((0,), dtype=empty_dtype)
    return jnp.concatenate([part.reshape(-1) for part in parts])


def pack_complete_blocks(
    space: _native.HomSpace,
    blocks: Iterable[tuple[object, object]] | Mapping[Any, object],
    *,
    dtype: DTypeLike | None,
) -> Array:
    block_arrays = SectorDict(blocks)
    if space.sector_spec == _native.Trivial:
        total_dim = storage_dim(space)
        if total_dim == 0:
            for coupled, value in block_arrays.items():
                if jnp.asarray(value, dtype=dtype).size != 0:
                    raise ValueError(f"unexpected block sector {coupled}")
            return jnp.zeros((0,), dtype=dtype)

        coupled = ()
        if coupled not in block_arrays:
            raise ValueError(f"missing data for block sector {coupled}")

        dims = space.dims
        expected_shape = (
            math.prod(dims[: space.numout]),
            math.prod(dims[space.numout :]),
        )
        value = jnp.asarray(block_arrays[coupled], dtype=dtype)
        actual_shape = tuple(value.shape)
        if actual_shape != expected_shape:
            raise ValueError(
                f"block sector {coupled} has shape {actual_shape}; "
                f"expected {expected_shape}",
            )
        for extra_coupled, extra_value in block_arrays.items():
            if extra_coupled != coupled and jnp.asarray(
                extra_value,
                dtype=dtype,
            ).size != 0:
                raise ValueError(f"unexpected block sector {extra_coupled}")
        return value.reshape((total_dim,))

    flat_blocks: list[Array] = []
    for coupled, block in _blockstructure_items(space):
        if coupled not in block_arrays:
            raise ValueError(f"missing data for block sector {coupled}")

        expected_shape = (block.row_dim, block.col_dim)
        value = jnp.asarray(block_arrays[coupled], dtype=dtype)
        actual_shape = tuple(value.shape)
        if actual_shape != expected_shape:
            raise ValueError(
                f"block sector {coupled} has shape {actual_shape}; "
                f"expected {expected_shape}",
            )
        flat_blocks.append(jnp.reshape(value, (-1,)))

    for coupled, value in block_arrays.items():
        if _find_blockstructure(space, coupled, suppress_invalid=True) is not None:
            continue
        array = jnp.asarray(value, dtype=dtype)
        if array.size != 0:
            raise ValueError(f"unexpected block sector {coupled}")

    if flat_blocks:
        return jnp.concatenate(tuple(flat_blocks), axis=0)
    return jnp.zeros((0,), dtype=dtype)


def pack_blocks(
    space: _native.HomSpace,
    blocks: Iterable[tuple[object, object]] | Mapping[Any, object],
    *,
    dtype: DTypeLike | None,
) -> Array:
    block_arrays = SectorDict(blocks)
    if space.sector_spec == _native.Trivial:
        total_dim = storage_dim(space)
        if total_dim == 0:
            return jnp.zeros((0,), dtype=dtype)

        dims = space.dims
        expected_shape = (
            math.prod(dims[: space.numout]),
            math.prod(dims[space.numout :]),
        )
        value = block_arrays.get(())
        if value is None:
            value = jnp.zeros(expected_shape, dtype=dtype)
        else:
            value = jnp.asarray(value, dtype=dtype)
            actual_shape = tuple(value.shape)
            if actual_shape != expected_shape:
                raise ValueError(
                    f"block {()} has shape {actual_shape}; "
                    f"expected {expected_shape}",
                )
        return value.reshape((total_dim,))

    flat_blocks: list[Array] = []
    for coupled, block in _blockstructure_items(space):
        expected_shape = (block.row_dim, block.col_dim)
        value = block_arrays.get(coupled)
        if value is None:
            value = jnp.zeros(expected_shape, dtype=dtype)
        else:
            value = jnp.asarray(value, dtype=dtype)
            actual_shape = tuple(value.shape)
            if actual_shape != expected_shape:
                raise ValueError(
                    f"block {coupled} has shape {actual_shape}; "
                    f"expected {expected_shape}",
                )
        flat_blocks.append(jnp.reshape(value, (-1,)))

    if flat_blocks:
        return jnp.concatenate(tuple(flat_blocks), axis=0)
    return jnp.zeros((0,), dtype=dtype)


def normalize_fusiontree_pair_key(
    key: object,
) -> tuple[_native.FusionTree, _native.FusionTree]:
    if not isinstance(key, tuple) or len(key) != 2:
        raise TypeError("TensorMap indices must be a pair of FusionTree objects")
    row_tree, col_tree = key
    if not isinstance(row_tree, _native.FusionTree) or not isinstance(
        col_tree,
        _native.FusionTree,
    ):
        raise TypeError("TensorMap indices must be a pair of FusionTree objects")
    return row_tree, col_tree
