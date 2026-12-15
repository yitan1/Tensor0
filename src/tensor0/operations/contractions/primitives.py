from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TypeAlias, cast

import jax.numpy as jnp

from ... import _native
from ..._stride._tensor_ops import _strided_tensortrace, _structural_entries
from ...structure.layout import get_degeneracystructure, get_sectorstructure
from ...structure.spaces import hom, sector_spec, storage_dim
from ...tensor._metric import _accumulation_dtype
from ...tensor.dense import _trivial_dense_array
from ...tensor.linalg import _compose
from ...tensor.storage import _require_jax_storage_data, _require_unbatched_storage
from ...tensor.tensor_map import TensorMap
from ..transforms import (
    _has_shared_permute,
    _is_identity_permutation,
    _permute_to_adjoint_destination,
    _treepermuter,
    permute,
    twist,
)

# Only these nontrivial sectors allow ordinary interchange and deferred adjoints.
_BOSONIC_LAYOUT_SECTORS = (
    _native.U1Irrep,
    _native.Z2Irrep,
    _native.Z3Irrep,
    _native.Z4Irrep,
    _native.SU2Irrep,
    _native.U1SU2Irrep,
)


def _can_plan_layout(tensor: TensorMap) -> bool:
    # Moving non-Abelian recoupling before matmul can promote narrow operands.
    spec = tensor.space.sector_spec
    if spec in (_native.SU2Irrep, _native.U1SU2Irrep):
        return jnp.result_type(tensor.dtype, jnp.float32) == tensor.dtype
    return spec in _BOSONIC_LAYOUT_SECTORS


AxisRef: TypeAlias = tuple[int, int]
OutputRefs: TypeAlias = tuple[tuple[AxisRef, ...], tuple[AxisRef, ...]]
TraceAxes: TypeAlias = tuple[tuple[int, ...], tuple[int, ...]]
TraceOutput: TypeAlias = tuple[tuple[int, ...], tuple[int, ...]]
_TraceCoefficient: TypeAlias = int | float | complex
_TraceEntry: TypeAlias = tuple[int, int, _TraceCoefficient]


@dataclass(frozen=True)
class _ContractionPlan:
    left_permutation: TraceOutput
    right_permutation: TraceOutput
    copy_cost: int
    reversed_operands: bool = False
    output_permutation: TraceOutput = ((), ())


def _normalize_axis_tuple(
    value: object,
    rank: int,
    tuple_label: str,
    axis_label: str,
) -> tuple[int, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{tuple_label} must be a tuple")

    normalized: list[int] = []
    for axis in value:
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise TypeError(f"{axis_label} must be an int")
        if axis < 0 or axis >= rank:
            raise ValueError(f"{axis_label} is out of range")
        normalized.append(axis)
    return tuple(normalized)


def _normalize_axes(
    value: object,
    left_rank: int,
    right_rank: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("axes must be a tuple of length 2")

    left_axes = _normalize_axis_tuple(
        value[0],
        left_rank,
        "axes for operand 0",
        "axis for operand 0",
    )
    right_axes = _normalize_axis_tuple(
        value[1],
        right_rank,
        "axes for operand 1",
        "axis for operand 1",
    )
    if len(left_axes) != len(right_axes):
        raise ValueError("axes must contract the same number of left and right axes")
    return left_axes, right_axes


def _normalize_conjugate(value: object) -> tuple[bool, bool]:
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("conjugate must be a tuple of length 2")
    if not all(isinstance(flag, bool) for flag in value):
        raise TypeError("conjugate entries must be bool")
    return value


def _normalize_output(value: object, ranks: tuple[int, int]) -> OutputRefs:
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("output must be a tuple of length 2")

    groups: list[tuple[AxisRef, ...]] = []
    for group in value:
        if not isinstance(group, tuple):
            raise TypeError("output partitions must be tuples")

        refs: list[AxisRef] = []
        for ref in group:
            if not isinstance(ref, tuple) or len(ref) != 2:
                raise TypeError("each output reference must be a tuple of length 2")
            operand, axis = ref
            if isinstance(operand, bool) or not isinstance(operand, int):
                raise TypeError("output operand must be an int")
            if operand not in (0, 1):
                raise ValueError("output operand must be 0 or 1")
            if isinstance(axis, bool) or not isinstance(axis, int):
                raise TypeError("output axis must be an int")
            if axis < 0 or axis >= ranks[operand]:
                raise ValueError("output axis is out of range")
            refs.append((operand, axis))
        groups.append(tuple(refs))

    return groups[0], groups[1]


def _validate_coverage(
    axes: tuple[tuple[int, ...], tuple[int, ...]],
    output: OutputRefs,
    ranks: tuple[int, int],
) -> None:
    for operand, rank in enumerate(ranks):
        partition = axes[operand] + tuple(
            axis
            for group in output
            for ref_operand, axis in group
            if ref_operand == operand
        )
        if len(partition) != rank or len(set(partition)) != rank:
            raise ValueError(
                f"each original axis of operand {operand} must appear exactly once"
            )


def _adjoint_axis(space: _native.HomSpace, axis: int) -> int:
    if axis < space.numout:
        return space.numin + axis
    return axis - space.numout


def _permutation_copy_cost(
    space: _native.HomSpace,
    permutation: TraceOutput,
) -> int:
    if _has_shared_permute(space, *permutation):
        return 0
    return storage_dim(space)


def _select_contraction_plan(
    spaces: tuple[_native.HomSpace, _native.HomSpace],
    contracted_axes: tuple[tuple[int, ...], tuple[int, ...]],
    open_axes: tuple[tuple[int, ...], tuple[int, ...]],
    output_permutation: TraceOutput | None = None,
    allow_reversal: bool = False,
) -> _ContractionPlan:
    # Keep left-sorted pairs first on ties. Sorting by the other operand often
    # yields exactly the same pairing order, especially for aligned products.
    pairs = sorted(zip(*contracted_axes, strict=True))
    orders = [pairs]
    if len(pairs) > 1:
        by_right = sorted(pairs, key=lambda pair: pair[1])
        if by_right != pairs:
            orders.append(by_right)

    nleft, nright = map(len, open_axes)
    if output_permutation is None:
        output_permutation = (tuple(range(nleft)), tuple(range(nleft, nleft + nright)))
    candidates = []
    for reverse in ((False, True) if allow_reversal else (False,)):
        left, right = (1, 0) if reverse else (0, 1)
        output = output_permutation
        if reverse:
            output = (
                tuple(i + nright if i < nleft else i - nleft for i in output[0]),
                tuple(i + nright if i < nleft else i - nleft for i in output[1]),
            )

        # Only the open axes determine the result space, not the ordering of
        # contracted pairs. An identity output needs no space construction.
        split = len(open_axes[left])
        output_cost = 0
        if output != (tuple(range(split)), tuple(range(split, nleft + nright))):
            canonical_space = hom(
                spaces[left].permute(open_axes[left], contracted_axes[left]).codomain,
                spaces[right].permute(contracted_axes[right], open_axes[right]).domain,
            )
            output_cost = _permutation_copy_cost(canonical_space, output)

        for order in orders:
            lhs = (open_axes[left], tuple(pair[left] for pair in order))
            rhs = (tuple(pair[right] for pair in order), open_axes[right])
            cost = (
                _permutation_copy_cost(spaces[left], lhs)
                + _permutation_copy_cost(spaces[right], rhs)
                + output_cost
            )
            plan = _ContractionPlan(lhs, rhs, cost, reverse, output)
            if cost == 0:
                return plan
            candidates.append(plan)
    return min(candidates, key=lambda plan: plan.copy_cost)


def _normalize_trace_axes(value: object, rank: int) -> TraceAxes:
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("axes must be a tuple of length 2")

    left_axes = _normalize_axis_tuple(
        value[0],
        rank,
        "trace partitions",
        "trace axis",
    )
    right_axes = _normalize_axis_tuple(
        value[1],
        rank,
        "trace partitions",
        "trace axis",
    )
    if len(left_axes) != len(right_axes):
        raise ValueError("axes must trace the same number of left and right axes")
    return left_axes, right_axes


def _normalize_trace_output(value: object, rank: int) -> TraceOutput:
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("output must be a tuple of length 2")

    return (
        _normalize_axis_tuple(
            value[0],
            rank,
            "output partitions",
            "output axis",
        ),
        _normalize_axis_tuple(
            value[1],
            rank,
            "output partitions",
            "output axis",
        ),
    )


def _validate_trace_coverage(
    axes: TraceAxes,
    output: TraceOutput,
    rank: int,
) -> None:
    partition = axes[0] + axes[1] + output[0] + output[1]
    if len(partition) != rank or len(set(partition)) != rank:
        raise ValueError("each original axis must appear exactly once")


def _prepare_contraction_operand(
    value: TensorMap,
    permutation: TraceOutput,
    conjugate: bool,
    symmetric_boson: bool,
) -> TensorMap:
    if not conjugate:
        return permute(value, permutation)
    if not symmetric_boson:
        return permute(value.adjoint(), permutation)

    adjoint_space = hom(value.space.domain, value.space.codomain)
    parent_permutation = (
        tuple(_adjoint_axis(adjoint_space, axis) for axis in permutation[1]),
        tuple(_adjoint_axis(adjoint_space, axis) for axis in permutation[0]),
    )
    return _permute_to_adjoint_destination(value, *parent_permutation)


def tensorcontract(
    left: TensorMap,
    right: TensorMap,
    *,
    axes: tuple[tuple[int, ...], tuple[int, ...]],
    output: OutputRefs,
    conjugate: tuple[bool, bool] = (False, False),
) -> TensorMap:
    if not isinstance(left, TensorMap) or not isinstance(right, TensorMap):
        raise TypeError("left and right must be TensorMap instances")

    _require_unbatched_storage(left.storage.data, "tensorcontract()")
    _require_unbatched_storage(right.storage.data, "tensorcontract()")
    ranks = (left.numind, right.numind)
    left_axes, right_axes = _normalize_axes(axes, *ranks)
    output_refs = _normalize_output(output, ranks)
    conjugate_flags = _normalize_conjugate(conjugate)
    _validate_coverage((left_axes, right_axes), output_refs, ranks)

    if left.space.sector_spec != right.space.sector_spec:
        raise ValueError("left and right must use the same sector family")

    left_space = (
        hom(left.space.domain, left.space.codomain)
        if conjugate_flags[0]
        else left.space
    )
    right_space = (
        hom(right.space.domain, right.space.codomain)
        if conjugate_flags[1]
        else right.space
    )

    mapped_left_axes = tuple(
        _adjoint_axis(left.space, axis) if conjugate_flags[0] else axis
        for axis in left_axes
    )
    mapped_right_axes = tuple(
        _adjoint_axis(right.space, axis) if conjugate_flags[1] else axis
        for axis in right_axes
    )
    for left_axis, right_axis in zip(
        mapped_left_axes,
        mapped_right_axes,
    ):
        if left_space[left_axis].dual() != right_space[right_axis]:
            raise ValueError("contracted axes must be dual-compatible")

    left_contracted = set(left_axes)
    right_contracted = set(right_axes)
    open_left = tuple(axis for axis in range(ranks[0]) if axis not in left_contracted)
    open_right = tuple(
        axis for axis in range(ranks[1]) if axis not in right_contracted
    )
    mapped_open_left = tuple(
        _adjoint_axis(left.space, axis) if conjugate_flags[0] else axis
        for axis in open_left
    )
    mapped_open_right = tuple(
        _adjoint_axis(right.space, axis) if conjugate_flags[1] else axis
        for axis in open_right
    )
    canonical_refs = tuple((0, axis) for axis in open_left) + tuple(
        (1, axis) for axis in open_right
    )
    canonical_positions = {
        ref: position for position, ref in enumerate(canonical_refs)
    }
    output_permutation = (
        tuple(canonical_positions[ref] for ref in output_refs[0]),
        tuple(canonical_positions[ref] for ref in output_refs[1]),
    )

    if sector_spec(left_space) == _native.Trivial:
        left_permutation = (mapped_open_left, mapped_left_axes)
        right_permutation = (mapped_right_axes, mapped_open_right)
        right_canonical_space = right_space.permute(*right_permutation)
        left_canonical_space = left_space.permute(*left_permutation)
        canonical_result_space = hom(
            left_canonical_space.codomain,
            right_canonical_space.domain,
        )
        destination_space = canonical_result_space.permute(*output_permutation)
        return _trivial_tensorcontract_validated(
            left,
            right,
            destination_space,
            (left_axes, right_axes),
            output_permutation,
            conjugate_flags,
        )

    symmetric_boson = sector_spec(left_space) in _BOSONIC_LAYOUT_SECTORS
    plan = _select_contraction_plan(
        (left_space, right_space),
        (mapped_left_axes, mapped_right_axes),
        (mapped_open_left, mapped_open_right),
        output_permutation,
        allow_reversal=_can_plan_layout(left) and _can_plan_layout(right),
    )
    if plan.reversed_operands:
        left, right = right, left
        conjugate_flags = conjugate_flags[::-1]
    left_canonical = _prepare_contraction_operand(
        left, plan.left_permutation, conjugate_flags[0], symmetric_boson
    )
    right_canonical = _prepare_contraction_operand(
        right, plan.right_permutation, conjugate_flags[1], symmetric_boson
    )
    right_twist_indices = tuple(
        axis
        for axis in range(len(plan.right_permutation[0]))
        if right_canonical.space[axis].is_dual
    )
    right_canonical = twist(right_canonical, right_twist_indices)
    canonical_result = _compose(left_canonical, right_canonical)
    return permute(canonical_result, plan.output_permutation)


def _trivial_tensorcontract_validated(
    left: TensorMap,
    right: TensorMap,
    destination_space: _native.HomSpace,
    axes: tuple[tuple[int, ...], tuple[int, ...]],
    output_permutation: tuple[tuple[int, ...], tuple[int, ...]],
    conjugate: tuple[bool, bool],
) -> TensorMap:
    left_value = _trivial_dense_array(left)
    right_value = _trivial_dense_array(right)
    if conjugate[0]:
        left_value = jnp.conj(left_value)
    if conjugate[1]:
        right_value = jnp.conj(right_value)

    value = jnp.tensordot(left_value, right_value, axes=axes)
    flat_permutation = output_permutation[0] + output_permutation[1]
    if flat_permutation != tuple(range(value.ndim)):
        value = jnp.transpose(value, flat_permutation)
    result_dtype = jnp.result_type(left_value, right_value)
    return TensorMap(
        destination_space,
        jnp.asarray(value, dtype=result_dtype).reshape(-1),
    )


def tensortrace(
    tensor: TensorMap,
    *,
    axes: TraceAxes,
    output: TraceOutput,
    conjugate: bool = False,
) -> TensorMap:
    if not isinstance(tensor, TensorMap):
        raise TypeError("tensor must be a TensorMap instance")

    _require_unbatched_storage(tensor.storage.data, "tensortrace()")
    rank = tensor.numind
    trace_axes = _normalize_trace_axes(axes, rank)
    output_axes = _normalize_trace_output(output, rank)
    if not isinstance(conjugate, bool):
        raise TypeError("conjugate must be a bool")
    _validate_trace_coverage(trace_axes, output_axes, rank)

    source_space = (
        hom(tensor.space.domain, tensor.space.codomain)
        if conjugate
        else tensor.space
    )
    mapped_trace_axes: TraceAxes = (
        (
            tuple(_adjoint_axis(tensor.space, axis) for axis in trace_axes[0]),
            tuple(_adjoint_axis(tensor.space, axis) for axis in trace_axes[1]),
        )
        if conjugate
        else trace_axes
    )
    mapped_output_axes: TraceOutput = (
        (
            tuple(_adjoint_axis(tensor.space, axis) for axis in output_axes[0]),
            tuple(_adjoint_axis(tensor.space, axis) for axis in output_axes[1]),
        )
        if conjugate
        else output_axes
    )

    for left_axis, right_axis in zip(
        mapped_trace_axes[0],
        mapped_trace_axes[1],
    ):
        if source_space[left_axis].dual() != source_space[right_axis]:
            raise ValueError("paired trace axes must be dual-compatible")

    canonical_permutation = (
        mapped_output_axes[0] + mapped_trace_axes[0],
        mapped_output_axes[1] + mapped_trace_axes[1],
    )
    if not trace_axes[0]:
        source_value = tensor.adjoint() if conjugate else tensor
        return permute(source_value, canonical_permutation)

    is_trivial = sector_spec(source_space) == _native.Trivial
    source_value = tensor.adjoint() if conjugate and not is_trivial else tensor

    canonical_space = source_space.permute(*canonical_permutation)
    num_open_out = len(mapped_output_axes[0])
    num_open_in = len(mapped_output_axes[1])

    source_sector_spec = source_space.sector_spec
    destination_codomain = _native.make_product_space(
        source_sector_spec,
        canonical_space.codomain.spaces[:num_open_out],
    )
    destination_domain = _native.make_product_space(
        source_sector_spec,
        canonical_space.domain.spaces[:num_open_in],
    )
    destination_space = _native.make_hom_products(
        destination_codomain,
        destination_domain,
    )

    if is_trivial:
        return _trivial_tensortrace_validated(
            tensor,
            destination_space,
            canonical_permutation,
            num_open_out,
            len(trace_axes[0]),
            conjugate,
        )

    basis_transformer = _treepermuter(
        source_space,
        canonical_space,
        *canonical_permutation,
    )
    transformer = _native.trace_transformer(
        canonical_space,
        destination_space,
        get_sectorstructure(canonical_space),
        get_sectorstructure(destination_space),
        basis_transformer,
    )
    source_degeneracystructure = get_degeneracystructure(source_space)
    destination_degeneracystructure = get_degeneracystructure(destination_space)

    source_data = _require_jax_storage_data(
        source_value.storage.data,
        "tensortrace()",
    )
    entries, result_dtype = _structural_entries(
        _iter_trace_entries(transformer), _trace_result_dtype(source_data, transformer),
    )
    source_subblocks = source_degeneracystructure.subblockstructure
    destination_subblocks = destination_degeneracystructure.subblockstructure
    trace_count = len(trace_axes[0])
    flat_permutation = canonical_permutation[0] + canonical_permutation[1]
    if flat_permutation == tuple(range(rank)):
        flat_permutation = ()
    destination_data = _strided_tensortrace(
        source_data,
        destination_size=destination_degeneracystructure.total_dim,
        source_subblocks=source_subblocks,
        destination_subblocks=destination_subblocks,
        entries=entries,
        result_dtype=_accumulation_dtype(result_dtype) or result_dtype,
        permutation=flat_permutation,
        num_open_out=num_open_out,
        num_open_in=num_open_in,
        trace_count=trace_count,
    )

    return TensorMap(destination_space, destination_data.astype(result_dtype))


def _iter_trace_entries(
    transformer: _native.TreeTransformer,
) -> Iterator[_TraceEntry]:
    if transformer.kind == "abelian":
        for entry in transformer.abelian_data:
            yield entry.src, entry.dst, entry.coeff
        return
    if transformer.kind != "generic":
        raise ValueError(f"unsupported trace transformer kind {transformer.kind!r}")
    for group in transformer.generic_data:
        transform = group.transform
        for source_column, source_index in enumerate(group.src_indices):
            for destination_row, destination_index in enumerate(group.dst_indices):
                coefficient = cast(
                    _TraceCoefficient,
                    transform[destination_row, source_column],
                )
                if coefficient != 0:
                    yield source_index, destination_index, coefficient


def _trivial_tensortrace_validated(
    tensor: TensorMap,
    destination_space: _native.HomSpace,
    canonical_permutation: TraceOutput,
    num_open_out: int,
    trace_count: int,
    conjugate: bool,
) -> TensorMap:
    value = _trivial_dense_array(tensor)
    if conjugate:
        value = jnp.transpose(
            jnp.conj(value),
            tensor.domainind + tensor.codomainind,
        )
    result_dtype = value.dtype
    value = jnp.transpose(
        value,
        canonical_permutation[0] + canonical_permutation[1],
    )
    accumulator = _accumulation_dtype(result_dtype)
    for trace_index in reversed(range(trace_count)):
        value = jnp.trace(
            value,
            dtype=accumulator,
            axis1=num_open_out + trace_index,
            axis2=value.ndim - 1,
        )
    return TensorMap(
        destination_space,
        jnp.asarray(value, dtype=result_dtype).reshape(-1),
    )


def _trace_result_dtype(
    source_data: object,
    transformer: _native.TreeTransformer,
) -> jnp.dtype:
    dtype = jnp.asarray(source_data).dtype
    return (
        dtype
        if transformer.has_only_unit_coefficients
        else jnp.result_type(dtype, jnp.float32)
    )
