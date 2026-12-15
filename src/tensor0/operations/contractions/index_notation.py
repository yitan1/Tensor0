from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TypeAlias, cast

import jax.numpy as jnp

from ... import _native
from ...tensor.storage import _require_unbatched_storage
from ...tensor.tensor_map import TensorMap
from ..transforms import permute
from .primitives import _BOSONIC_LAYOUT_SECTORS, tensorcontract, tensortrace

_Label: TypeAlias = str | int
_LabelGroups: TypeAlias = tuple[tuple[_Label, ...], tuple[_Label, ...]]
_StringLabelGroups: TypeAlias = tuple[tuple[str, ...], tuple[str, ...]]
_LeafIds: TypeAlias = tuple[int, ...]
_TraceAxes: TypeAlias = tuple[tuple[int, ...], tuple[int, ...]]
_MetadataNode: TypeAlias = tuple[_LeafIds, _LabelGroups]
_ContractionStep: TypeAlias = tuple[_LeafIds, _LeafIds]
_StringSequence: TypeAlias = tuple[str, ...] | list[str]
_IntSequence: TypeAlias = tuple[int, ...] | list[int]
_NconLabels: TypeAlias = tuple[_IntSequence, ...] | list[_IntSequence]
_NconOutput: TypeAlias = tuple[_IntSequence, _IntSequence] | list[_IntSequence]


@dataclass(frozen=True)
class _IndexedTensor:
    tensor: TensorMap
    labels: tuple[_Label, ...]
    conjugate: bool

    @property
    def axis_groups(self) -> _TraceAxes:
        # Adjoint swaps the partitions but keeps parent axes within each group.
        groups = (self.tensor.codomainind, self.tensor.domainind)
        return (groups[1], groups[0]) if self.conjugate else groups


@dataclass(frozen=True)
class _TracePlan:
    trace_axes: _TraceAxes
    output_axes: _TraceAxes
    open_labels: _LabelGroups


@dataclass(frozen=True)
class _NodeValue:
    tensor: TensorMap
    labels: _LabelGroups
    axes: tuple[int, ...]
    conjugate: bool = False


_OperandInput: TypeAlias = (
    _IndexedTensor
    | tuple[TensorMap, str]
    | tuple[TensorMap, str, bool]
)


def idx(
    tensor: TensorMap,
    labels: str,
    *,
    conjugate: bool = False,
) -> _IndexedTensor:
    """Bind comma-separated visible-index labels to a contraction operand."""
    if not isinstance(tensor, TensorMap):
        raise TypeError("tensor must be a TensorMap")
    if not isinstance(labels, str):
        raise TypeError("labels must be a string")
    if not isinstance(conjugate, bool):
        raise TypeError("conjugate must be a bool")
    return _IndexedTensor(
        tensor,
        _parse_labels(labels, "labels"),
        conjugate,
    )


def contract(
    *operands: _OperandInput,
    output: str | tuple[str, str],
    order: _StringSequence | None = None,
) -> TensorMap:
    """Contract tensors connected by repeated visible-index labels.

    Explicit ``order`` gives every contracted label once; otherwise operands
    are folded from left to right.
    """
    if not operands:
        raise ValueError("contract() requires at least one operand")
    indexed_operands = tuple(
        _normalize_operand(operand, position)
        for position, operand in enumerate(operands)
    )
    output_labels = _parse_output(output)
    return _contract_network(
        indexed_operands,
        output_labels,
        order=_normalize_contract_order(
            order,
            indexed_operands,
            output_labels,
        ),
    )


def ncon(
    tensors: tuple[TensorMap, ...] | list[TensorMap],
    labels: _NconLabels,
    *,
    conjugate: tuple[bool, ...] | list[bool] | None = None,
    order: _IntSequence | None = None,
    output: _NconOutput | None = None,
) -> TensorMap:
    """Contract a network labeled by signed integers.

    Positive labels identify contracted pairs and must occur twice. Negative
    labels identify open indices and must occur once. By default, positive
    labels are contracted in increasing order and open labels are ordered as
    ``-1, -2, ...`` within their effective codomain and domain.
    """
    indexed_operands = _normalize_ncon_operands(
        tensors,
        labels,
        conjugate,
    )
    label_counts: Counter[int] = Counter(
        label
        for operand in indexed_operands
        for label in cast(tuple[int, ...], operand.labels)
    )
    _validate_ncon_occurrences(label_counts)
    positive_labels = tuple(sorted(label for label in label_counts if label > 0))
    negative_labels = tuple(sorted(label for label in label_counts if label < 0))
    output_labels = _normalize_ncon_output(
        output,
        indexed_operands,
        negative_labels,
    )
    contraction_order = _normalize_ncon_order(order, positive_labels)
    return _contract_network(
        indexed_operands,
        output_labels,
        order=contraction_order,
    )


def _contract_network(
    operands: tuple[_IndexedTensor, ...],
    output_labels: _LabelGroups,
    *,
    order: tuple[_Label, ...] | None,
) -> TensorMap:
    for operand in operands:
        _require_unbatched_storage(operand.tensor.storage.data, "contract()/ncon()")
    _validate_network(operands, output_labels)
    trace_plans = tuple(_build_trace_plan(operand) for operand in operands)
    planning_nodes: tuple[_MetadataNode, ...] = tuple(
        ((position,), plan.open_labels)
        for position, plan in enumerate(trace_plans)
    )
    steps = _contraction_steps(
        planning_nodes,
        order,
    )

    # Symmetric bosonic sectors use the same permutation/compose route, so an
    # intermediate can be written in its sole consumer's matrix orientation.
    # Trivial uses dense contraction; fermionic braiding/twists keep the
    # established orientation rather than assuming ordinary interchange.
    parent: dict[_LeafIds, tuple[_LeafIds, bool]] = {}
    plan_layouts = bool(steps) and (
        operands[0].tensor.space.sector_spec in _BOSONIC_LAYOUT_SECTORS
    )
    if plan_layouts:
        for left_ids, right_ids in steps:
            parent[left_ids] = (right_ids, True)
            parent[right_ids] = (left_ids, False)

    active_values: dict[_LeafIds, _NodeValue] = {}
    for position, (operand, plan) in enumerate(
        zip(operands, trace_plans, strict=True)
    ):
        # The primitive accepts parent axes even when its conjugate flag exposes
        # adjoint-visible spaces. Keep labels in the trace plan's logical order.
        if not plan.trace_axes[0] and (not operand.conjugate or plan_layouts):
            active_values[(position,)] = _NodeValue(
                operand.tensor, plan.open_labels,
                plan.output_axes[0] + plan.output_axes[1], operand.conjugate,
            )
        else:
            tensor = tensortrace(
                operand.tensor,
                axes=plan.trace_axes,
                output=plan.output_axes,
                conjugate=operand.conjugate,
            )
            active_values[(position,)] = _NodeValue(
                tensor, plan.open_labels, tuple(range(tensor.numind)),
            )

    for left_ids, right_ids in steps:
        left = active_values.pop(left_ids)
        right = active_values.pop(right_ids)
        merged_ids = _merge_leaf_ids(left_ids, right_ids)
        target = None
        if merged_ids in parent:
            sibling, is_left = parent[merged_ids]
            sibling_labels = {
                label for i in sibling for label in _flatten_labels(trace_plans[i].open_labels)
            }
            target = _open_labels(left.labels, right.labels)
            flat = _flatten_labels(target)
            contracted = tuple(label for label in flat if label in sibling_labels)
            if contracted:
                remaining = tuple(label for label in flat if label not in sibling_labels)
                target = (remaining, contracted) if is_left else (contracted, remaining)
        elif plan_layouts and any(output_labels) and all(
            operand.tensor.dtype in (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128)
            for operand in operands
        ):
            # Moving a tree transform before matmul can promote narrow inputs.
            target = output_labels
        active_values[merged_ids] = _contract_values(left, right, target)

    result_node = next(iter(active_values.values()))
    if result_node.labels == output_labels:
        return result_node.tensor
    result_positions = {
        label: axis for axis, label in enumerate(_flatten_labels(result_node.labels))
    }
    return permute(
        result_node.tensor,
        (
            tuple(result_positions[label] for label in output_labels[0]),
            tuple(result_positions[label] for label in output_labels[1]),
        ),
    )


def _build_trace_plan(operand: _IndexedTensor) -> _TracePlan:
    """Plan local self-traces and the effective order of open labels."""
    flattened = operand.labels
    local_positions: dict[_Label, list[int]] = defaultdict(list)
    for axis, label in enumerate(flattened):
        local_positions[label].append(axis)
    pairs = tuple(
        tuple(positions)
        for positions in local_positions.values()
        if len(positions) == 2
    )
    trace_axes = (
        tuple(pair[0] for pair in pairs),
        tuple(pair[1] for pair in pairs),
    )
    traced_axes = {axis for pair in pairs for axis in pair}
    rows, columns = operand.axis_groups
    output_axes = (
        tuple(axis for axis in rows if axis not in traced_axes),
        tuple(axis for axis in columns if axis not in traced_axes),
    )
    open_labels = (
        tuple(flattened[axis] for axis in output_axes[0]),
        tuple(flattened[axis] for axis in output_axes[1]),
    )
    return _TracePlan(trace_axes, output_axes, open_labels)


def _contraction_steps(
    nodes: tuple[_MetadataNode, ...],
    order: tuple[_Label, ...] | None,
) -> tuple[_ContractionStep, ...]:
    if order is None:
        return _left_to_right_steps(tuple(node[0] for node in nodes))
    return _ordered_steps(nodes, order)


def _left_to_right_steps(
    component_ids: tuple[_LeafIds, ...],
) -> tuple[_ContractionStep, ...]:
    steps: list[_ContractionStep] = []
    left_ids = component_ids[0]
    for right_ids in component_ids[1:]:
        steps.append((left_ids, right_ids))
        left_ids = _merge_leaf_ids(left_ids, right_ids)
    return tuple(steps)


def _ordered_steps(
    nodes: tuple[_MetadataNode, ...],
    order: tuple[_Label, ...],
) -> tuple[_ContractionStep, ...]:
    """Plan contractions, consuming every label shared by each chosen pair."""
    # Only membership matters here. Every surviving label occurs at most twice.
    state = {ids: set(_flatten_labels(labels)) for ids, labels in nodes}
    active_labels = set().union(*state.values())
    steps: list[_ContractionStep] = []

    for label in order:
        # Self-traces and labels consumed by an earlier pair are already gone.
        if label not in active_labels:
            continue
        left_ids, right_ids = sorted(
            leaf_ids for leaf_ids, labels in state.items()
            if label in labels
        )
        left_labels = state.pop(left_ids)
        right_labels = state.pop(right_ids)
        steps.append((left_ids, right_ids))
        state[_merge_leaf_ids(left_ids, right_ids)] = left_labels ^ right_labels
        active_labels.difference_update(left_labels & right_labels)

    steps.extend(_left_to_right_steps(tuple(sorted(state))))
    return tuple(steps)


def _merge_leaf_ids(left: _LeafIds, right: _LeafIds) -> _LeafIds:
    return tuple(sorted(left + right))


def _open_labels(left: _LabelGroups, right: _LabelGroups) -> _LabelGroups:
    shared = set(_flatten_labels(left)).intersection(_flatten_labels(right))
    return (
        tuple(label for label in left[0] + right[0] if label not in shared),
        tuple(label for label in left[1] + right[1] if label not in shared),
    )


def _contract_values(
    left: _NodeValue,
    right: _NodeValue,
    target: _LabelGroups | None = None,
) -> _NodeValue:
    left_positions = dict(zip(_flatten_labels(left.labels), left.axes, strict=True))
    right_positions = dict(zip(_flatten_labels(right.labels), right.axes, strict=True))
    # The contraction order follows the left operand, not set iteration order.
    shared = tuple(label for label in left_positions if label in right_positions)
    left_axes = tuple(left_positions[label] for label in shared)
    right_axes = tuple(right_positions[label] for label in shared)
    next_labels = target if target is not None else _open_labels(left.labels, right.labels)

    def ref(label: _Label) -> tuple[int, int]:
        if label in left_positions:
            return (0, left_positions[label])
        return (1, right_positions[label])

    output_refs = (
        tuple(ref(label) for label in next_labels[0]),
        tuple(ref(label) for label in next_labels[1]),
    )
    tensor = tensorcontract(
        left.tensor,
        right.tensor,
        axes=(left_axes, right_axes),
        output=output_refs,
        conjugate=(left.conjugate, right.conjugate),
    )
    return _NodeValue(tensor, next_labels, tuple(range(tensor.numind)))


def _flatten_labels(labels: _LabelGroups) -> tuple[_Label, ...]:
    return labels[0] + labels[1]


def _normalize_operand(operand: _OperandInput, position: int) -> _IndexedTensor:
    if isinstance(operand, _IndexedTensor):
        return operand
    if not isinstance(operand, tuple) or len(operand) not in (2, 3):
        raise TypeError(
            f"operand {position} must be created by idx() or be a tuple "
            "of (TensorMap, labels[, conjugate])"
        )

    if len(operand) == 2:
        tensor, labels = operand
        return idx(tensor, labels)

    tensor, labels, conjugate = operand
    return idx(tensor, labels, conjugate=conjugate)


def _parse_output(output: object) -> _StringLabelGroups:
    if isinstance(output, str):
        if output.count(";") != 1:
            raise ValueError("output string must contain exactly one ';'")
        codomain, domain = output.split(";")
    elif isinstance(output, tuple) and len(output) == 2:
        codomain, domain = output
        if not isinstance(codomain, str) or not isinstance(domain, str):
            raise TypeError("output tuple entries must be strings")
    else:
        raise TypeError("output must be a string or a tuple of two strings")
    return (
        _parse_labels(codomain, "output codomain"),
        _parse_labels(domain, "output domain"),
    )


def _parse_labels(text: str, clause_name: str) -> tuple[str, ...]:
    if not text.strip():
        return ()
    labels = tuple(label.strip() for label in text.split(","))
    for label in labels:
        if not label.isidentifier():
            raise ValueError(
                f"{clause_name} contains invalid label {label!r}"
            )
    return labels


def _validate_network(
    operands: tuple[_IndexedTensor, ...],
    output_labels: _LabelGroups,
) -> None:
    sector_spec = operands[0].tensor.space.sector_spec
    occurrences: dict[_Label, list[_native.ElementarySpace]] = defaultdict(list)
    for tensor_index, operand in enumerate(operands):
        if len(operand.labels) != operand.tensor.numind:
            raise ValueError(
                f"operand {tensor_index} must have one label per tensor index"
            )
        if operand.tensor.space.sector_spec != sector_spec:
            raise ValueError("all tensors must use the same sector family")

        for axis, label in enumerate(operand.labels):
            effective_space = (
                operand.tensor.space[axis].dual()
                if operand.conjugate
                else operand.tensor.space[axis]
            )
            occurrences[label].append(effective_space)

    output_flat = _flatten_labels(output_labels)
    if len(output_flat) != len(set(output_flat)):
        raise ValueError("each output label must appear exactly once")
    output_set = set(output_flat)
    for label in output_flat:
        count = len(occurrences.get(label, ()))
        if count != 1:
            raise ValueError(
                f"output label {label!r} must occur exactly once in the inputs"
            )

    for label, entries in occurrences.items():
        if label in output_set:
            continue
        if len(entries) != 2:
            raise ValueError(
                f"contracted label {label!r} must occur exactly twice"
            )
        if entries[0].dual() != entries[1]:
            raise ValueError(
                f"contracted label {label!r} must join dual-compatible spaces"
            )


def _normalize_sequence(value: object, name: str) -> tuple[object, ...]:
    if not isinstance(value, (tuple, list)):
        raise TypeError(f"{name} must be a tuple or list")
    return tuple(value)


def _normalize_ncon_operands(
    tensors: tuple[TensorMap, ...] | list[TensorMap],
    labels: _NconLabels,
    conjugate: tuple[bool, ...] | list[bool] | None,
) -> tuple[_IndexedTensor, ...]:
    tensor_values = _normalize_sequence(tensors, "tensors")
    label_values = _normalize_sequence(labels, "labels")
    if not tensor_values:
        raise ValueError("ncon() requires at least one tensor")
    if len(label_values) != len(tensor_values):
        raise ValueError("tensors and labels must have the same length")
    if not all(isinstance(tensor, TensorMap) for tensor in tensor_values):
        raise TypeError("tensors must contain only TensorMap instances")
    tensor_maps = cast(tuple[TensorMap, ...], tensor_values)

    normalized_labels: list[tuple[int, ...]] = []
    for position, (tensor, tensor_labels) in enumerate(
        zip(tensor_maps, label_values, strict=True)
    ):
        group = _normalize_sequence(
            tensor_labels,
            f"labels for tensor {position}",
        )
        normalized_group = tuple(
            _normalize_integer_label(label, "tensor labels")
            for label in group
        )
        if len(normalized_group) != tensor.numind:
            raise ValueError(
                f"labels for tensor {position} must match its visible rank"
            )
        normalized_labels.append(normalized_group)

    conjugate_flags = _normalize_ncon_conjugate(
        conjugate,
        len(tensor_maps),
    )
    return tuple(
        _IndexedTensor(tensor, tensor_labels, conjugate_flag)
        for tensor, tensor_labels, conjugate_flag in zip(
            tensor_maps,
            normalized_labels,
            conjugate_flags,
            strict=True,
        )
    )


def _normalize_contract_order(
    order: object,
    operands: tuple[_IndexedTensor, ...],
    output_labels: _StringLabelGroups,
) -> tuple[str, ...] | None:
    if order is None:
        return None
    values = _normalize_sequence(order, "order")
    if not all(isinstance(value, str) for value in values):
        raise TypeError("order must contain only strings")
    normalized = cast(tuple[str, ...], values)
    if any(not label.isidentifier() for label in normalized):
        raise ValueError("order contains an invalid label")

    output_set = set(_flatten_labels(output_labels))
    contracted_labels = {
        label
        for operand in operands
        for label in cast(tuple[str, ...], operand.labels)
        if label not in output_set
    }
    if (
        len(normalized) != len(set(normalized))
        or set(normalized) != contracted_labels
    ):
        raise ValueError(
            "order must contain every contracted label exactly once"
        )
    return normalized


def _normalize_integer_label(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must contain only integers")
    if value == 0:
        raise ValueError("ncon label 0 is invalid")
    return value


def _normalize_ncon_conjugate(
    conjugate: object,
    tensor_count: int,
) -> tuple[bool, ...]:
    if conjugate is None:
        return (False,) * tensor_count
    values = _normalize_sequence(conjugate, "conjugate")
    if len(values) != tensor_count:
        raise ValueError("conjugate must match the number of tensors")
    if not all(isinstance(value, bool) for value in values):
        raise TypeError("conjugate must contain only bool values")
    return cast(tuple[bool, ...], values)


def _validate_ncon_occurrences(label_counts: Counter[int]) -> None:
    for label, count in label_counts.items():
        if label > 0 and count != 2:
            raise ValueError(
                f"positive label {label} must occur exactly twice"
            )
        if label < 0 and count != 1:
            raise ValueError(
                f"negative label {label} must occur exactly once"
            )


def _normalize_ncon_output(
    output: object,
    operands: tuple[_IndexedTensor, ...],
    negative_labels: tuple[int, ...],
) -> _LabelGroups:
    if output is None:
        groups: tuple[list[int], list[int]] = ([], [])
        for operand in operands:
            tensor_labels = cast(tuple[int, ...], operand.labels)
            for group, axes in zip(groups, operand.axis_groups, strict=True):
                group.extend(tensor_labels[axis] for axis in axes if tensor_labels[axis] < 0)
        return (
            tuple(sorted(groups[0], reverse=True)),
            tuple(sorted(groups[1], reverse=True)),
        )

    partitions = _normalize_sequence(output, "output")
    if len(partitions) != 2:
        raise ValueError("output must contain codomain and domain partitions")
    normalized: list[tuple[int, ...]] = []
    for partition in partitions:
        values = _normalize_sequence(partition, "output partitions")
        group = tuple(
            _normalize_integer_label(value, "output") for value in values
        )
        if any(label > 0 for label in group):
            raise ValueError("output may contain only negative labels")
        normalized.append(group)
    flattened = normalized[0] + normalized[1]
    if len(flattened) != len(set(flattened)):
        raise ValueError("each output label must appear exactly once")
    if set(flattened) != set(negative_labels):
        raise ValueError("output must contain every negative label exactly once")
    return normalized[0], normalized[1]


def _normalize_ncon_order(
    order: object,
    positive_labels: tuple[int, ...],
) -> tuple[int, ...]:
    if order is None:
        return positive_labels
    values = _normalize_sequence(order, "order")
    normalized = tuple(
        _normalize_integer_label(value, "order") for value in values
    )
    if any(label < 0 for label in normalized):
        raise ValueError("order may contain only positive labels")
    if (
        len(normalized) != len(set(normalized))
        or set(normalized) != set(positive_labels)
    ):
        raise ValueError("order must contain every positive label exactly once")
    return normalized
