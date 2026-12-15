from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import jax
from jax import Array
import jax.numpy as jnp

from .. import _native
from ..tensor._tolerances import nonnegative_tolerance
from ..tensor.sector_vector import SectorVector

SectorKey = tuple[int, ...]
KeepIndices = dict[SectorKey, tuple[int, ...]]
_Entries = list[tuple[SectorKey, int, float, int]]


class _TruncationStrategy:
    def __and__(self, other: object) -> _CombinedTruncation:
        return _CombinedTruncation("intersection", self, _ensure_strategy(other))

    def __or__(self, other: object) -> _CombinedTruncation:
        return _CombinedTruncation("union", self, _ensure_strategy(other))


@dataclass(frozen=True)
class NoTruncation(_TruncationStrategy):
    pass


@dataclass(frozen=True)
class TruncationByRank(_TruncationStrategy):
    howmany: int
    by: Callable[[float], float]
    rev: bool


@dataclass(frozen=True)
class TruncationByValue(_TruncationStrategy):
    atol: float
    rtol: float
    by: Callable[[float], float]
    keep_below: bool


@dataclass(frozen=True)
class TruncationByError(_TruncationStrategy):
    atol: float
    rtol: float


@dataclass(frozen=True)
class TruncationSpace(_TruncationStrategy):
    space: _native.ElementarySpace
    by: Callable[[float], float]
    rev: bool


@dataclass(frozen=True)
class _CombinedTruncation(_TruncationStrategy):
    op: str
    left: _TruncationStrategy
    right: _TruncationStrategy


def notrunc() -> NoTruncation:
    return NoTruncation()


def truncrank(
    howmany: int,
    *,
    by: Callable[[float], float] = abs,
    rev: bool = True,
) -> TruncationByRank:
    if isinstance(howmany, bool) or not isinstance(howmany, int):
        raise TypeError("truncrank() requires an integer rank")
    if howmany < 0:
        raise ValueError("truncrank() rank must be non-negative")
    _check_callable_by(by)
    return TruncationByRank(howmany, by, rev)


def trunctol(
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
    by: Callable[[float], float] = abs,
    keep_below: bool = False,
) -> TruncationByValue:
    _check_callable_by(by)
    return TruncationByValue(
        nonnegative_tolerance(atol, "atol"), nonnegative_tolerance(rtol, "rtol"), by, keep_below,
    )


def truncerror(*, atol: float = 0.0, rtol: float = 0.0) -> TruncationByError:
    return TruncationByError(
        nonnegative_tolerance(atol, "atol"), nonnegative_tolerance(rtol, "rtol"),
    )


def truncspace(
    space: _native.ElementarySpace,
    *,
    by: Callable[[float], float] = abs,
    rev: bool = True,
) -> TruncationSpace:
    if not isinstance(space, _native.ElementarySpace):
        raise TypeError("truncspace() requires an ElementarySpace")
    if space.is_dual:
        raise ValueError("truncation space must not be dual")
    _check_callable_by(by)
    return TruncationSpace(space, by, rev)


def _check_callable_by(by: object) -> None:
    if not callable(by):
        raise TypeError("by must be callable")


def _ensure_strategy(value: object) -> _TruncationStrategy:
    if isinstance(value, _TruncationStrategy):
        return value
    raise TypeError("truncation strategy expected")


def _find_truncated_indices(
    values: SectorVector,
    strategy: _TruncationStrategy,
    entries: _Entries,
) -> KeepIndices:
    if isinstance(strategy, NoTruncation):
        return {sector: tuple(range(dim)) for sector, dim in values.sectors}
    if isinstance(strategy, TruncationByRank):
        return _rank_indices(values, strategy, entries)
    if isinstance(strategy, TruncationByValue):
        return _value_indices(values, strategy, entries)
    if isinstance(strategy, TruncationByError):
        return _error_indices(values, strategy, entries)
    if isinstance(strategy, TruncationSpace):
        return _space_indices(values, strategy, entries)
    if isinstance(strategy, _CombinedTruncation):
        left = _find_truncated_indices(values, strategy.left, entries)
        right = _find_truncated_indices(values, strategy.right, entries)
        return _combine_indices(values, left, right, strategy.op)
    raise TypeError("unsupported truncation strategy")


def _rank_indices(values: SectorVector, strategy: TruncationByRank, entries: _Entries) -> KeepIndices:
    result = _empty_indices(values)
    used = 0
    for sector, index, _value, weight in _sorted_entries(entries, strategy.by, strategy.rev):
        if used + weight > strategy.howmany:
            continue
        result[sector].append(index)
        used += weight
    return _freeze_indices(result)


def _value_indices(values: SectorVector, strategy: TruncationByValue, entries: _Entries) -> KeepIndices:
    # Keep the inclusive absolute boundary in its original units.
    scale, relative = _scaled_threshold(entries, 0.0, strategy.rtol)
    cutoff = max(strategy.atol, scale * relative)
    result = _empty_indices(values)
    for sector, index, value, _weight in entries:
        score = strategy.by(value)
        keep = score <= cutoff if strategy.keep_below else score >= cutoff
        if keep:
            result[sector].append(index)
    return _freeze_indices(result)


def _error_indices(values: SectorVector, strategy: TruncationByError, entries: _Entries) -> KeepIndices:
    # The entire spectrum fits; do not re-estimate its norm by pairwise hypot.
    if strategy.rtol >= 1:
        return _freeze_indices(_empty_indices(values))
    scale, budget = _scaled_threshold(entries, strategy.atol, strategy.rtol)
    discarded = 0.0
    keep = _all_index_sets(values)
    for sector, index, value, weight in _sorted_entries(entries, abs, False):
        candidate = math.hypot(discarded, math.sqrt(weight) * (value / scale))
        if candidate > budget:
            break
        keep[sector].remove(index)
        discarded = candidate
    return _freeze_indices({sector: sorted(indices) for sector, indices in keep.items()})


def _space_indices(values: SectorVector, strategy: TruncationSpace, entries: _Entries) -> KeepIndices:
    if values.sector_type != strategy.space.sector_spec:
        raise ValueError("truncation space sector family must match singular values")
    limits = dict(strategy.space.sectors)
    candidates: dict[SectorKey, list[tuple[int, float]]] = {sector: [] for sector in values.keys()}
    for sector, index, value, _ in entries:
        candidates[sector].append((index, value))
    result = _empty_indices(values)
    for sector, block in candidates.items():
        block.sort(key=lambda item: strategy.by(item[1]), reverse=strategy.rev)
        result[sector] = sorted(index for index, _ in block[:limits.get(sector, 0)])
    return _freeze_indices(result)


def _combine_indices(
    values: SectorVector,
    left: KeepIndices,
    right: KeepIndices,
    op: str,
) -> KeepIndices:
    result = _empty_indices(values)
    for sector, dim in values.sectors:
        left_set = set(left.get(sector, ()))
        right_set = set(right.get(sector, ()))
        if op == "intersection":
            selected = left_set & right_set
        elif op == "union":
            selected = left_set | right_set
        else:
            raise ValueError(f"unknown truncation combination {op!r}")
        result[sector].extend(index for index in range(dim) if index in selected)
    return _freeze_indices(result)


def _truncation_error(values: SectorVector, indices: KeepIndices, entries: _Entries) -> Array:
    keep = {sector: set(index_tuple) for sector, index_tuple in indices.items()}
    error = math.hypot(*(
        math.sqrt(weight) * value for sector, index, value, weight in entries
        if index not in keep[sector]
    ))
    return jnp.asarray(error, dtype=values.storage.data.dtype)


def _scaled_threshold(entries: _Entries, atol: float, rtol: float) -> tuple[float, float]:
    # Compare errors in scaled units: the full norm can overflow even when
    # its relative threshold is finite. Scale absolute-only budgets by atol.
    if not rtol:
        return (atol, 1.0) if atol else (1.0, 0.0)
    largest = max((value for _, _, value, _ in entries), default=0.0)
    scale = max(largest, atol) or 1.0
    norm = math.hypot(*(math.sqrt(weight) * (value / scale) for _, _, value, weight in entries))
    return scale, max(atol / scale, norm * rtol)


def _entries(values: SectorVector) -> _Entries:
    # Selection and discarded-weight calculation share a single host snapshot.
    packed = jax.device_get(values.storage.data)
    entries: _Entries = []
    for sector, interval in values.structure.items():
        weight = values.sector_type.quantum_dim(sector)
        for index, raw_value in enumerate(packed[interval]):
            entries.append((sector, index, float(abs(raw_value)), weight))
    return entries


def _sorted_entries(entries: _Entries, by: Callable[[float], float], rev: bool) -> _Entries:
    return sorted(entries, key=lambda entry: by(entry[2]), reverse=rev)


def _empty_indices(values: SectorVector) -> dict[SectorKey, list[int]]:
    return {sector: [] for sector in values.keys()}


def _all_index_sets(values: SectorVector) -> dict[SectorKey, set[int]]:
    return {sector: set(range(dim)) for sector, dim in values.sectors}


def _freeze_indices(indices: dict[SectorKey, list[int]]) -> KeepIndices:
    return {sector: tuple(index_list) for sector, index_list in indices.items()}
