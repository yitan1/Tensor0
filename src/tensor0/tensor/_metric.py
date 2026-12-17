from __future__ import annotations

import math
from typing import TYPE_CHECKING

import jax
from jax import Array
import jax.numpy as jnp

from .. import _native
from ..structure.layout import _blockstructure_items
from .storage import _require_jax_storage_data

if TYPE_CHECKING:
    from .tensor_map import TensorMap


def _metric_blocks(space: _native.HomSpace) -> tuple[tuple[slice, int], ...]:
    sector_type = space.sector_spec
    if sector_type == _native.Trivial:
        return () if 0 in space.dims else ((slice(None), 1),)
    return tuple(
        (slice(block.start, block.stop), sector_type.quantum_dim(sector))
        for sector, block in _blockstructure_items(space)
    )


def _accumulation_dtype(dtype: jnp.dtype) -> jnp.dtype | None:
    """Override JAX's default only when partial sums need wider storage."""
    return jnp.dtype(jnp.float32) if dtype in (jnp.float16, jnp.bfloat16) else None


def _weighted_norm(data: Array, blocks: tuple[tuple[slice, int], ...], p: float) -> Array:
    """Compute a quantum-dimension weighted norm without squaring unscaled entries."""
    # Unit weights need no layout in the JIT key, even across different spaces.
    if all(weight == 1 for _, weight in blocks):
        blocks = ()
    if p == 2:
        return _two_norm(data, blocks)
    return _scaled_norm(data, blocks, p)


@jax.jit(static_argnums=(1,))
def _two_norm(data: Array, blocks: tuple[tuple[slice, int], ...]) -> Array:
    return _scaled_norm(data, blocks, 2.0)


def _scaled_norm(data: Array, blocks: tuple[tuple[slice, int], ...], p: float) -> Array:
    if not jnp.issubdtype(data.dtype, jnp.inexact):
        data = data.astype(jnp.result_type(data, 0.0))
    result_dtype = jnp.real(data).dtype
    if (accumulator := _accumulation_dtype(result_dtype)) is not None:
        data = data.astype(accumulator)
    magnitude = jnp.abs(data)
    if p == math.inf:
        return jnp.max(magnitude, initial=0).astype(result_dtype)
    if not math.isfinite(p) or p <= 0:
        raise ValueError("norm() requires positive finite p or inf")

    # The scale cancels algebraically; don't differentiate through the maximum.
    maximum = jax.lax.stop_gradient(jnp.max(magnitude, initial=0))
    scale = jnp.where((maximum > 0) & jnp.isfinite(maximum), maximum, 1)
    if p == 2:
        # abs(z) is not differentiable at zero, but its squared modulus is smooth.
        terms = jnp.square(jnp.real(data) / scale)
        if jnp.issubdtype(data.dtype, jnp.complexfloating):
            terms = terms + jnp.square(jnp.imag(data) / scale)
    else:
        terms = (magnitude / scale) ** p
    if not blocks:
        total = jnp.sum(terms)
    else:
        total = jnp.zeros((), dtype=terms.dtype)
        for interval, weight in blocks:
            total = total + jnp.asarray(weight, dtype=terms.dtype) * jnp.sum(terms[interval])
    return (scale * total ** (1.0 / p)).astype(result_dtype)


def _jax_cotangent_to_riesz_gradient(cotangent: TensorMap) -> TensorMap:
    """Convert a JAX coordinate cotangent to a TensorMap Riesz gradient."""

    data = _require_jax_storage_data(
        cotangent.storage.data,
        "TensorMap gradient conversion",
        allow_batch=True,
    )
    if not jnp.issubdtype(data.dtype, jnp.inexact):
        raise TypeError("TensorMap gradients require real or complex storage")

    coordinate = jnp.conj(data) if jnp.issubdtype(
        data.dtype,
        jnp.complexfloating,
    ) else data
    blocks = _metric_blocks(cotangent.space)
    if all(weight == 1 for _, weight in blocks):
        return jax.tree.map(lambda _: coordinate, cotangent)

    real_dtype = jnp.real(coordinate).dtype
    pieces = tuple(
        coordinate[..., interval] / jnp.asarray(weight, dtype=real_dtype)
        for interval, weight in blocks
    )
    return jax.tree.map(lambda _: jnp.concatenate(pieces, axis=-1), cotangent)
