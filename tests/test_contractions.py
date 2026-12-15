from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tensor0.operations.contractions.primitives as contractions
import tensor0.operations.transforms as transforms
from tensor0._stride._tensor_ops import _strided_tensortrace
from tests.stride.support.availability import check_cuda_rejection, native_available
from tensor0 import (
    ComplexSpace,
    FermionNumber,
    FermionParity,
    FermionParitySU2Irrep,
    FermionParityU1Irrep,
    FermionParityU1SU2Irrep,
    SU2Irrep,
    TensorMap,
    Trivial,
    U1Irrep,
    U1SU2Irrep,
    Z2Irrep,
    Z3Irrep,
    Z4Irrep,
    contract,
    from_dense,
    hom,
    idx,
    ncon,
    permute,
    scalar,
    space,
    tensorcontract,
    tensortrace,
    to_dense,
)
from tensor0.structure import get_degeneracystructure
from tests.cases import (
    InaccessibleVectorData,
    assert_allclose,
    dense_contract as _dense_contract,
    is_contiguous_subblock,
)


# Shared fixtures and independent dense oracles.
@pytest.fixture
def checked_trace_route(monkeypatch):
    calls = []
    assert contractions._strided_tensortrace is _strided_tensortrace

    def execute(source, **arguments):
        arguments["entries"] = tuple(arguments["entries"])
        calls.append(arguments)
        return _strided_tensortrace(source, **arguments)

    monkeypatch.setattr(contractions, "_strided_tensortrace", execute)
    yield calls
    assert calls


_SECTOR_CASES = (
    pytest.param(U1Irrep, 0, 1, id="u1"),
    pytest.param(Z2Irrep, 0, 1, id="z2"),
    pytest.param(Z3Irrep, 0, 1, id="z3"),
    pytest.param(Z4Irrep, 0, 1, id="z4"),
    pytest.param(SU2Irrep, 1, 2, id="su2"),
    pytest.param(FermionParity, 1, -1, id="fermion-parity"),
    pytest.param(FermionNumber, (0, 1), -1, id="fermion-number"),
    pytest.param(
        FermionParityU1Irrep,
        (1, 0),
        -1,
        id="fermion-parity-u1",
    ),
    pytest.param(U1SU2Irrep, (0, 1), 2, id="u1-su2"),
    pytest.param(
        FermionParitySU2Irrep,
        (1, 1),
        -2,
        id="fermion-parity-su2",
    ),
    pytest.param(
        FermionParityU1SU2Irrep,
        (1, 0, 1),
        -2,
        id="fermion-parity-u1-su2",
    ),
)


def _tensor(target, dtype=jnp.float32):
    size = get_degeneracystructure(target).total_dim
    data = jnp.arange(1, size + 1, dtype=jnp.float32)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        data = data + 1j * (data + 1)
    return TensorMap(target, data.astype(dtype))


def _metadata_only_tensor(target):
    size = get_degeneracystructure(target).total_dim
    return TensorMap(target, InaccessibleVectorData(size))


def _neutral_endomorphism():
    factor = space(U1Irrep, {0: 1})
    return _metadata_only_tensor(hom((factor,), (factor,)))


# Binary contraction primitive.
@pytest.mark.parametrize(
    ("metadata", "error", "match"),
    [
        (
            {"axes": [(1,), (0,)]},
            TypeError,
            "axes.*tuple",
        ),
        (
            {"axes": ((True,), (0,))},
            TypeError,
            "axis.*int",
        ),
        (
            {"axes": ((-1,), (0,))},
            ValueError,
            "axis.*out of range",
        ),
        (
            {"axes": ((0, 0), (0, 1))},
            ValueError,
            "exactly once",
        ),
        (
            {"axes": ((1,), ())},
            ValueError,
            "same number",
        ),
        (
            {"output": ((), ((1, 1),))},
            ValueError,
            "exactly once",
        ),
        (
            {"output": (((0, 0), (0, 0)), ((1, 1),))},
            ValueError,
            "exactly once",
        ),
        (
            {"output": (((2, 0),), ((1, 1),))},
            ValueError,
            "operand.*0 or 1",
        ),
        (
            {"output": (((0, -1),), ((1, 1),))},
            ValueError,
            "output axis.*out of range",
        ),
        (
            {"conjugate": (False,)},
            TypeError,
            "conjugate.*tuple.*length 2",
        ),
        (
            {"conjugate": (False, 0)},
            TypeError,
            "conjugate.*bool",
        ),
    ],
    ids=[
        "axes-outer-not-tuple",
        "bool-axis",
        "negative-axis",
        "duplicate-contracted-axis",
        "unequal-contracted-counts",
        "incomplete-coverage",
        "duplicate-output-reference",
        "invalid-output-operand",
        "negative-output-axis",
        "conjugate-wrong-length",
        "conjugate-non-bool",
    ],
)
def test_tensorcontract_rejects_invalid_metadata(metadata, error, match):
    factor = space(U1Irrep, {0: 1})
    left = _tensor(hom((factor,), (factor,)))
    right = _tensor(hom((factor,), (factor,)))
    arguments = {
        "axes": ((1,), (0,)),
        "output": (((0, 0),), ((1, 1),)),
        "conjugate": (False, False),
    }
    arguments.update(metadata)

    with pytest.raises(error, match=match):
        tensorcontract(left, right, **arguments)


def test_tensorcontract_rejects_non_tensor_inputs():
    factor = space(U1Irrep, {0: 1})
    tensor = _tensor(hom((factor,), (factor,)))
    metadata = {
        "axes": ((1,), (0,)),
        "output": (((0, 0),), ((1, 1),)),
        "conjugate": (False, False),
    }

    with pytest.raises(TypeError, match="left and right.*TensorMap"):
        tensorcontract(object(), tensor, **metadata)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="left and right.*TensorMap"):
        tensorcontract(tensor, object(), **metadata)  # pyright: ignore[reportArgumentType]


def test_tensorcontract_rejects_mismatched_sector_families():
    u1 = space(U1Irrep, {0: 1})
    z2 = space(Z2Irrep, {0: 1})
    left = _tensor(hom((u1,), (u1,)))
    right = _tensor(hom((z2,), (z2,)))

    with pytest.raises(ValueError, match="sector family"):
        tensorcontract(
            left,
            right,
            axes=((1,), (0,)),
            output=(((0, 0),), ((1, 1),)),
            conjugate=(False, False),
        )


def test_tensorcontract_rejects_non_dual_contracted_spaces():
    charge_zero = space(U1Irrep, {0: 1})
    charge_one = space(U1Irrep, {1: 1})
    left = _tensor(hom((charge_zero,), (charge_zero,)))
    right = _tensor(hom((charge_one,), (charge_one,)))

    with pytest.raises(ValueError, match="dual.*compatible"):
        tensorcontract(
            left,
            right,
            axes=((1,), (0,)),
            output=(((0, 0),), ((1, 1),)),
            conjugate=(False, False),
        )


def test_tensorcontract_composition_matches_matmul():
    a = space(U1Irrep, {0: 2})
    x = space(U1Irrep, {0: 3})
    b = space(U1Irrep, {0: 4})
    left = _tensor(hom((a,), (x,)))
    right = _tensor(hom((x,), (b,)))

    result = tensorcontract(
        left,
        right,
        axes=((1,), (0,)),
        output=(((0, 0),), ((1, 1),)),
    )
    expected = left @ right

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


def test_tensorcontract_fermion_parity_composition_without_twist_is_positive():
    odd = space(FermionParity, {1: 1})
    target = hom((odd,), (odd,))
    left = TensorMap(target, jnp.array([2.0], dtype=jnp.float32))
    right = TensorMap(target, jnp.array([3.0], dtype=jnp.float32))

    result = tensorcontract(
        left,
        right,
        axes=((1,), (0,)),
        output=(((0, 0),), ((1, 1),)),
    )

    assert_allclose(result.storage.data, jnp.array([6.0], dtype=jnp.float32))


def test_tensorcontract_fermion_parity_dual_right_codomain_applies_twist():
    odd = space(FermionParity, {1: 1})
    odd_dual = odd.dual()
    left = TensorMap(
        hom((odd,), (odd_dual,)),
        jnp.array([2.0], dtype=jnp.float32),
    )
    right = TensorMap(
        hom((odd_dual,), (odd,)),
        jnp.array([3.0], dtype=jnp.float32),
    )

    result = tensorcontract(
        left,
        right,
        axes=((1,), (0,)),
        output=(((0, 0),), ((1, 1),)),
    )

    # TensorKit: twist(odd) * 2 * 3 == -6.
    assert_allclose(result.storage.data, jnp.array([-6.0], dtype=jnp.float32))


def test_tensorcontract_product_sector_applies_component_twist():
    factor = space(FermionParityU1SU2Irrep, {(1, 0, 0): 1})
    dual = factor.dual()
    left = TensorMap(
        hom((factor,), (dual,)),
        jnp.array([2.0], dtype=jnp.float32),
    )
    right = TensorMap(
        hom((dual,), (factor,)),
        jnp.array([3.0], dtype=jnp.float32),
    )

    result = tensorcontract(
        left,
        right,
        axes=((1,), (0,)),
        output=(((0, 0),), ((1, 1),)),
    )

    assert_allclose(
        result.storage.data,
        jnp.array([-6.0], dtype=jnp.float32),
    )


def test_tensorcontract_left_conjugation_uses_tensor_adjoint():
    factor = space(U1Irrep, {0: 1})
    target = hom((factor,), (factor,))
    left = TensorMap(target, jnp.array([2.0 + 3.0j], dtype=jnp.complex64))
    right = TensorMap(target, jnp.array([5.0 - 7.0j], dtype=jnp.complex64))

    result = tensorcontract(
        left,
        right,
        axes=((0,), (0,)),
        output=(((0, 1),), ((1, 1),)),
        conjugate=(True, False),
    )

    assert_allclose(
        result.storage.data,
        jnp.array([-11.0 - 29.0j], dtype=jnp.complex64),
    )


def test_tensorcontract_right_conjugation_remaps_twist_after_permutation():
    odd = space(FermionParity, {1: 1})
    even = space(FermionParity, {0: 1})
    left = TensorMap(
        hom((odd,), (odd,)),
        jnp.array([2.0], dtype=jnp.float32),
    )
    right = TensorMap(
        hom((odd, even), (odd,)),
        jnp.array([3.0], dtype=jnp.float32),
    )

    result = tensorcontract(
        left,
        right,
        axes=((0, 1), (0, 2)),
        output=(((1, 1),), ()),
        conjugate=(False, True),
    )

    assert_allclose(result.storage.data, jnp.array([-6.0], dtype=jnp.float32))


def test_tensorcontract_partial_contraction_matches_dense():
    a = space(U1Irrep, {0: 2})
    x = space(U1Irrep, {0: 3})
    b = space(U1Irrep, {0: 4})
    c = space(U1Irrep, {0: 5})
    d = space(U1Irrep, {0: 6})
    left = _tensor(hom((a, x), (c,)))
    right = _tensor(hom((x.dual(), b), (d,)))
    axes = ((1,), (0,))
    output = (((0, 0), (1, 1)), ((0, 2), (1, 2)))

    result = tensorcontract(left, right, axes=axes, output=output)

    assert result.numout == 2
    assert result.numin == 2
    assert_allclose(to_dense(result), _dense_contract(left, right, axes, output))


def test_tensorcontract_planner_copies_the_smaller_axis_ordering_operand():
    open_left = space(U1Irrep, {0: 2})
    contracted_left = space(U1Irrep, {0: 3})
    contracted_right = space(U1Irrep, {0: 4})
    open_right = space(U1Irrep, {0: 1})
    left_space = hom((open_left,), (contracted_left, contracted_right))
    right_space = hom(
        (
            left_space[2].dual(),
            left_space[1].dual(),
        ),
        (open_right,),
    )
    axes = ((2, 1), (0, 1))
    output = (((0, 0),), ((1, 2),))

    plan = contractions._select_contraction_plan(
        (left_space, right_space),
        axes,
        ((0,), (2,)),
    )

    assert plan.left_permutation == ((0,), (1, 2))
    assert plan.right_permutation == ((1, 0), (2,))
    assert plan.copy_cost == 12

    left = _tensor(left_space)
    right = _tensor(right_space)
    result = tensorcontract(left, right, axes=axes, output=output)
    assert_allclose(to_dense(result), _dense_contract(left, right, axes, output))


def test_tensorcontract_su2_nontrivial_fusion_tree_transform_matches_dense():
    half = space(SU2Irrep, {1: 1})
    left = _tensor(hom((half, half, half), (half,)))
    right = _tensor(hom((half.dual(), half, half), (half,)))
    axes = ((2,), (0,))
    output = (((0, 0), (0, 1), (1, 1), (1, 2)), ((0, 3), (1, 3)))

    result = tensorcontract(left, right, axes=axes, output=output)

    assert_allclose(to_dense(result), _dense_contract(left, right, axes, output))


def test_tensorcontract_without_contracted_axes_matches_dense_tensor_product():
    a = space(U1Irrep, {0: 2})
    b = space(U1Irrep, {0: 3})
    left = _tensor(hom((a,), ()))
    right = _tensor(hom((), (b,)))
    axes = ((), ())
    output = (((0, 0),), ((1, 0),))

    result = tensorcontract(left, right, axes=axes, output=output)

    assert_allclose(to_dense(result), _dense_contract(left, right, axes, output))


def test_tensorcontract_all_visible_axes_matches_dense_scalar():
    a = space(U1Irrep, {0: 2})
    x = space(U1Irrep, {0: 3})
    left = _tensor(hom((a,), (x,)))
    right = _tensor(hom((x,), (a,)))
    axes = ((0, 1), (1, 0))
    output = ((), ())

    result = tensorcontract(left, right, axes=axes, output=output)

    assert result.numind == 0
    assert_allclose(to_dense(result), _dense_contract(left, right, axes, output))


def test_tensorcontract_rejects_invalid_metadata_before_accessing_storage():
    factor = space(U1Irrep, {0: 1})
    left_space = hom((factor,), (factor,))
    right_space = hom((factor,), (factor,))
    left = TensorMap(
        left_space,
        InaccessibleVectorData(get_degeneracystructure(left_space).total_dim),
    )
    right = TensorMap(
        right_space,
        InaccessibleVectorData(get_degeneracystructure(right_space).total_dim),
    )

    with pytest.raises(ValueError, match="exactly once"):
        tensorcontract(
            left,
            right,
            axes=((1,), (0,)),
            output=((), ((1, 1),)),
        )


# Single-tensor trace primitive.
@pytest.mark.parametrize(
    ("metadata", "error", "match"),
    [
        ({"axes": [(0,), (1,)]}, TypeError, "axes.*tuple.*length 2"),
        ({"axes": ((0,), [1])}, TypeError, "trace partitions.*tuple"),
        ({"axes": ((True,), (1,))}, TypeError, "trace axis.*int"),
        ({"axes": ((-1,), (1,))}, ValueError, "trace axis.*out of range"),
        ({"axes": ((0, 1), (1,))}, ValueError, "same number"),
        ({"axes": ((0, 0), (1, 1))}, ValueError, "exactly once"),
        ({"output": [(), ()]}, TypeError, "output.*tuple.*length 2"),
        ({"output": ([], ())}, TypeError, "output partitions.*tuple"),
        ({"output": ((True,), ())}, TypeError, "output axis.*int"),
        ({"output": ((-1,), ())}, ValueError, "output axis.*out of range"),
        ({"conjugate": 0}, TypeError, "conjugate.*bool"),
    ],
    ids=[
        "axes-outer-not-tuple",
        "axes-partition-not-tuple",
        "bool-trace-axis",
        "negative-trace-axis",
        "unequal-pair-counts",
        "duplicate-trace-axis",
        "output-outer-not-tuple",
        "output-partition-not-tuple",
        "bool-output-axis",
        "negative-output-axis",
        "conjugate-non-bool",
    ],
)
def test_tensortrace_rejects_invalid_metadata_before_storage_access(
    metadata,
    error,
    match,
):
    tensor = _neutral_endomorphism()
    arguments = {
        "axes": ((0,), (1,)),
        "output": ((), ()),
        "conjugate": False,
    }
    arguments.update(metadata)

    with pytest.raises(error, match=match):
        tensortrace(tensor, **arguments)


def test_tensortrace_rejects_non_tensor_input():
    with pytest.raises(TypeError, match="tensor.*TensorMap"):
        tensortrace(
            object(),  # pyright: ignore[reportArgumentType]
            axes=((), ()),
            output=((), ()),
        )


def test_tensortrace_rejects_non_dual_trace_spaces_before_storage_access():
    charge_one = space(U1Irrep, {1: 1})
    charge_two = space(U1Irrep, {2: 1})
    tensor = _metadata_only_tensor(hom((charge_one,), (charge_two,)))

    with pytest.raises(ValueError, match="trace axes.*dual-compatible"):
        tensortrace(tensor, axes=((0,), (1,)), output=((), ()))


def test_tensortrace_rejects_non_jax_storage_after_metadata_validation():
    tensor = _neutral_endomorphism()

    with pytest.raises(TypeError, match="tensortrace.*JAX-backed storage"):
        tensortrace(tensor, axes=((0,), (1,)), output=((), ()))


def test_tensortrace_empty_trace_accepts_output_permutation():
    first = space(U1Irrep, {0: 2})
    second = space(U1Irrep, {0: 3})
    third = space(U1Irrep, {0: 4})
    tensor = _tensor(hom((first, second), (third,)))
    expected = permute(tensor, ((2, 0), (1,)))

    result = tensortrace(
        tensor,
        axes=((), ()),
        output=((2, 0), (1,)),
    )

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


def test_tensortrace_empty_trace_identity_reuses_input(monkeypatch):
    factor = space(U1Irrep, {0: 2})
    tensor = _tensor(hom((factor,), (factor,)))

    def fail_metadata(*_args):
        raise AssertionError("zero trace must not request native trace metadata")

    monkeypatch.setattr(
        contractions._native,
        "trace_transformer",
        fail_metadata,
    )

    result = tensortrace(
        tensor,
        axes=((), ()),
        output=((0,), (1,)),
    )

    assert result is tensor


def test_tensortrace_rebuilds_trace_metadata_and_reuses_cached_basis(monkeypatch):
    factor = space(U1Irrep, {0: 2})
    tensor = _tensor(hom((factor,), (factor,)))
    native_trace_transformer = contractions._native.trace_transformer
    native_tree_braider = transforms._native.tree_braider
    trace_calls = 0
    basis_calls = 0

    def count_trace_calls(*args):
        nonlocal trace_calls
        trace_calls += 1
        return native_trace_transformer(*args)

    def count_basis_calls(*args):
        nonlocal basis_calls
        basis_calls += 1
        return native_tree_braider(*args)

    transforms._clear_tree_transformer_caches_for_tests()
    monkeypatch.setattr(
        contractions._native,
        "trace_transformer",
        count_trace_calls,
    )
    monkeypatch.setattr(transforms._native, "tree_braider", count_basis_calls)
    try:
        first = tensortrace(tensor, axes=((0,), (1,)), output=((), ()))
        second = tensortrace(tensor, axes=((0,), (1,)), output=((), ()))
    finally:
        transforms._clear_tree_transformer_caches_for_tests()

    assert trace_calls == 2
    assert basis_calls == 1
    assert_allclose(second.storage.data, first.storage.data)


@pytest.mark.usefixtures("checked_trace_route")
def test_tensortrace_conjugation_remaps_original_codomain_axes():
    traced = space(U1Irrep, {0: 2})
    open_left = space(U1Irrep, {0: 3})
    open_middle = space(U1Irrep, {0: 4})
    open_right = space(U1Irrep, {0: 5})
    tensor = _tensor(
        hom(
            (traced, traced.dual()),
            (open_left, open_middle, open_right),
        ),
        dtype=jnp.complex64,
    )
    expected_destination = hom(
        (open_left, open_right),
        (open_middle.dual(),),
    )
    adjoint_space = hom(tensor.space.domain, tensor.space.codomain)
    assert adjoint_space[0].dual() != adjoint_space[1]
    assert adjoint_space[3].dual() == adjoint_space[4]

    result = tensortrace(
        tensor,
        axes=((0,), (1,)),
        output=((2, 4), (3,)),
        conjugate=True,
    )
    dense = to_dense(tensor)
    adjoint_dense = jnp.transpose(jnp.conj(dense), (2, 3, 4, 0, 1))
    canonical_dense = jnp.transpose(adjoint_dense, (0, 2, 3, 1, 4))
    expected = jnp.trace(canonical_dense, axis1=2, axis2=4)

    assert result.space == expected_destination
    assert_allclose(to_dense(result), expected)


@pytest.mark.usefixtures("checked_trace_route")
def test_tensortrace_partial_trace_matches_dense_oracle():
    open_out = space(U1Irrep, {0: 2})
    traced = space(U1Irrep, {0: 3})
    open_in = space(U1Irrep, {0: 4})
    tensor = _tensor(hom((open_out, traced), (open_in, traced)))
    expected = jnp.trace(to_dense(tensor), axis1=1, axis2=3)

    result = tensortrace(
        tensor,
        axes=((1,), (3,)),
        output=((0,), (2,)),
    )

    assert result.space == hom((open_out,), (open_in,))
    assert_allclose(to_dense(result), expected)


@pytest.mark.parametrize(
    ("sector_type", "sector", "coefficient"),
    _SECTOR_CASES,
)
@pytest.mark.usefixtures("checked_trace_route")
def test_tensortrace_full_trace_across_sector_families(
    sector_type,
    sector,
    coefficient,
):
    factor = space(sector_type, {sector: 1})
    tensor = TensorMap(
        hom((factor,), (factor,)),
        jnp.asarray([3.0], dtype=jnp.float32),
    )

    result = tensortrace(tensor, axes=((0,), (1,)), output=((), ()))

    assert result.numind == 0
    assert result.space.codomain.sector_spec == factor.sector_spec
    assert_allclose(scalar(result), coefficient * tensor.storage.data[0])


@pytest.mark.usefixtures("checked_trace_route")
def test_tensortrace_su2_partial_trace_matches_dense_oracle():
    half = space(SU2Irrep, {1: 1})
    tensor = _tensor(hom((half, half), (half, half)))

    result = tensortrace(
        tensor,
        axes=((1,), (3,)),
        output=((0,), (2,)),
    )
    expected = jnp.trace(to_dense(tensor), axis1=1, axis2=3)

    assert result.space == hom((half,), (half,))
    assert_allclose(to_dense(result), expected)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
def test_tensortrace_su2_grouped_transform_matches_dense_oracle(dtype, monkeypatch, checked_trace_route):
    half = space(SU2Irrep, {1: 1})
    source = hom(
        (half, half, half, half.dual()),
        (),
    )
    tensor = _tensor(source, dtype=dtype)

    def fail_permute(*_args):
        raise AssertionError("nonempty tensortrace must not build canonical storage")

    monkeypatch.setattr(contractions, "permute", fail_permute)
    result = tensortrace(
        tensor,
        axes=((3,), (0,)),
        output=((1, 2), ()),
    )
    canonical_dense = jnp.transpose(to_dense(tensor), (1, 2, 3, 0))
    expected = jnp.trace(canonical_dense, axis1=2, axis2=3)

    assert result.space == hom((half, half), ())
    assert_allclose(to_dense(result), expected)
    entries = checked_trace_route[0]["entries"]
    assert len(entries) > 1
    assert any(coefficient not in (-1, 0, 1) for _, _, coefficient in entries)


@pytest.mark.usefixtures("checked_trace_route")
def test_tensortrace_su2_grouped_transform_handles_multiple_destination_rows():
    half = space(SU2Irrep, {1: 1})
    unit = space(SU2Irrep, {0: 1})
    source = hom(
        (half, half, half, half, unit, unit.dual()),
        (),
    )
    destination = hom((half, half, half, half), ())
    tensor = _tensor(source)

    result = tensortrace(
        tensor,
        axes=((4,), (5,)),
        output=((1, 2, 3, 0), ()),
    )
    canonical_dense = jnp.transpose(to_dense(tensor), (1, 2, 3, 0, 4, 5))
    expected = jnp.trace(canonical_dense, axis1=4, axis2=5)

    assert result.space == destination
    assert_allclose(to_dense(result), expected)


@pytest.mark.usefixtures("checked_trace_route")
def test_tensortrace_su2_grouped_transform_is_jittable_and_differentiable():
    half = space(SU2Irrep, {1: 1})
    source = hom((half, half, half, half.dual()), ())

    @jax.jit
    @jax.value_and_grad
    def traced_sum(data):
        result = tensortrace(
            TensorMap(source, data),
            axes=((3,), (0,)),
            output=((1, 2), ()),
        )
        return jnp.sum(result.storage.data)

    value, gradient = traced_sum(jnp.asarray([1.0, 2.0], dtype=jnp.float32))
    expected_gradient = jnp.asarray(
        [-(0.5**0.5), 1.5**0.5],
        dtype=jnp.float32,
    )

    assert_allclose(value, jnp.dot(expected_gradient, jnp.asarray([1.0, 2.0])))
    assert_allclose(gradient, expected_gradient)


@pytest.mark.skipif(not native_available(), reason="native CPU stride unavailable")
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32, jnp.complex64])
def test_tensortrace_su2_grouped_transform_is_one_native_reduction(checked_trace_route, dtype) -> None:
    half = space(SU2Irrep, {1: 1})
    source = hom((half, half, half, half.dual()), ())
    tensor = _tensor(source, dtype=dtype)

    def run(data):
        return tensortrace(
            TensorMap(source, data),
            axes=((3,), (0,)),
            output=((1, 2), ()),
        ).storage.data

    expected = run(tensor.storage.data)
    lowered = jax.jit(run).lower(tensor.storage.data)
    compiled = lowered.compile()
    stablehlo = str(lowered.compiler_ir(dialect="stablehlo")).lower()
    result = compiled(tensor.storage.data)
    result.block_until_ready()

    assert stablehlo.count("stablehlo.custom_call") == 1
    assert "tensor0_stride_reduction_" in stablehlo
    assert "@tensor0_stride1_" not in stablehlo
    assert "dot_general" not in stablehlo
    assert "gather" not in stablehlo
    assert "scatter" not in stablehlo
    assert "structured_reduction" not in stablehlo
    tolerance = 2e-3 if dtype == jnp.float16 else 1e-5
    for factor in (1, 2):
        np.testing.assert_allclose(compiled(tensor.storage.data * factor), expected * factor,
                                   rtol=tolerance, atol=1e-6)
    for count in (0, 2):
        batch = jnp.broadcast_to(tensor.storage.data, (count, *tensor.storage.data.shape))
        np.testing.assert_allclose(jax.jit(jax.vmap(run))(batch),
                                   jnp.broadcast_to(expected, (count, *expected.shape)),
                                   rtol=tolerance, atol=1e-6)


@pytest.mark.usefixtures("checked_trace_route")
def test_tensortrace_su2_grouped_transform_nested_transpose_is_closed() -> None:
    half = space(SU2Irrep, {1: 1})
    unit = space(SU2Irrep, {0: 1})
    source = hom(
        (half, half, half, half, unit, unit.dual()),
        (),
    )
    tensor = _tensor(source)

    def run(data):
        return tensortrace(
            TensorMap(source, data),
            axes=((4,), (5,)),
            output=((1, 2, 3, 0), ()),
        ).storage.data

    value = run(tensor.storage.data)
    pullback = jax.vjp(run, tensor.storage.data)[1]
    roundtrip = jax.linear_transpose(
        pullback,
        jnp.zeros_like(value),
    )((tensor.storage.data,))[0]

    assert_allclose(roundtrip, value)


@pytest.mark.usefixtures("checked_trace_route")
def test_tensortrace_dual_fermion_orientation_matches_trace():
    factor = space(FermionParity, {1: 1}).dual()
    tensor = TensorMap(
        hom((factor,), (factor,)),
        jnp.asarray([3 + 4j], dtype=jnp.complex64),
    )

    result = tensortrace(tensor, axes=((0,), (1,)), output=((), ()))

    assert_allclose(scalar(result), tensor.storage.data[0])
    assert_allclose(scalar(result), tensor.tr())


@pytest.mark.usefixtures("checked_trace_route")
def test_tensortrace_reversed_fermion_orientation_matches_canonical_trace():
    odd = space(FermionParity, {1: 1})
    tensor = TensorMap(
        hom((odd,), (odd,)),
        jnp.asarray([3 + 4j], dtype=jnp.complex64),
    )

    result = tensortrace(tensor, axes=((1,), (0,)), output=((), ()))
    canonical = permute(tensor, ((1,), (0,)))
    expected = tensortrace(canonical, axes=((0,), (1,)), output=((), ()))

    assert_allclose(result.storage.data, expected.storage.data)


@pytest.mark.usefixtures("checked_trace_route")
def test_tensortrace_partial_trace_reorders_and_repartitions_open_axes():
    first_out = space(U1Irrep, {0: 2})
    traced = space(U1Irrep, {0: 2})
    second_out = space(U1Irrep, {0: 3})
    first_in = space(U1Irrep, {0: 4})
    second_in = space(U1Irrep, {0: 5})
    tensor = _tensor(
        hom(
            (first_out, traced, second_out),
            (first_in, traced, second_in),
        )
    )

    result = tensortrace(
        tensor,
        axes=((1,), (4,)),
        output=((5, 0), (2, 3)),
    )
    expected = jnp.trace(to_dense(tensor), axis1=1, axis2=4)
    expected = jnp.transpose(expected, (3, 0, 1, 2))

    assert result.space == hom(
        (second_in.dual(), first_out),
        (second_out.dual(), first_in),
    )
    assert_allclose(to_dense(result), expected)


@pytest.mark.usefixtures("checked_trace_route")
def test_tensortrace_multiple_pairs_updates_column_axis_after_each_trace():
    open_out = space(U1Irrep, {0: 2})
    first_trace = space(U1Irrep, {0: 2})
    second_trace = space(U1Irrep, {0: 3})
    open_in = space(U1Irrep, {0: 4})
    tensor = _tensor(
        hom(
            (open_out, first_trace, second_trace),
            (open_in, first_trace, second_trace),
        )
    )

    result = tensortrace(
        tensor,
        axes=((1, 2), (4, 5)),
        output=((0,), (3,)),
    )
    expected = jnp.einsum("aijbij->ab", to_dense(tensor))

    assert result.space == hom((open_out,), (open_in,))
    assert_allclose(to_dense(result), expected)


@pytest.mark.usefixtures("checked_trace_route")
def test_tensortrace_handles_strided_subblocks():
    first = space(U1Irrep, {0: 2, 1: 1})
    second = space(U1Irrep, {0: 1, 1: 1})
    traced = space(U1Irrep, {0: 1})
    source = hom((first, second, traced), (first, second, traced))
    destination = hom((first, second), (first, second))
    source_degeneracy = get_degeneracystructure(source)
    destination_degeneracy = get_degeneracystructure(destination)
    assert any(
        not is_contiguous_subblock(subblock)
        for subblock in source_degeneracy.subblockstructure
    )
    assert any(
        not is_contiguous_subblock(subblock)
        for subblock in destination_degeneracy.subblockstructure
    )
    tensor = _tensor(source)

    result = tensortrace(
        tensor,
        axes=((2,), (5,)),
        output=((0, 1), (3, 4)),
    )
    expected = jnp.trace(to_dense(tensor), axis1=2, axis2=5)

    assert result.space == destination
    assert_allclose(to_dense(result), expected)


@pytest.mark.parametrize(
    "dtype",
    [jnp.float32, jnp.complex64],
    ids=["float32", "complex64"],
)
def test_tensortrace_unit_coefficients_preserve_dtype(dtype, checked_trace_route):
    factor = space(U1Irrep, {0: 2})
    tensor = _tensor(hom((factor,), (factor,)), dtype=dtype)

    result = tensortrace(tensor, axes=((0,), (1,)), output=((), ()))

    assert result.numind == 0
    assert result.space.codomain.sector_spec == factor.sector_spec
    assert result.storage.data.dtype == dtype
    assert_allclose(scalar(result), tensor.tr())
    assert checked_trace_route[0]["result_dtype"] == jnp.dtype(dtype)


@pytest.mark.parametrize("dtype,diagonal,expected", [
    (jnp.float16, [40000, 40000, -40000, -39968], 32),
    (jnp.bfloat16, [4096, 1, -4096, 1], 2),
])
@pytest.mark.parametrize("trivial", [False, True])
def test_low_precision_tensortrace_rounds_after_all_axes(dtype, diagonal, expected, trivial):
    factor = ComplexSpace(2) if trivial else space(U1Irrep, {0: 2})
    target = hom((factor, factor), (factor, factor))

    def run(data):
        x = TensorMap(target, data)
        return scalar(tensortrace(x, axes=((0, 1), (2, 3)), output=((), ())))

    data = jnp.diag(jnp.array(diagonal, dtype=dtype)).reshape(-1)
    if not trivial and check_cuda_rejection(data, lambda: run(data), result_dtype=jnp.float32, op="reduction"):
        return
    for fn in (run, jax.jit(run)):
        result = fn(data)
        assert result.dtype == dtype
        assert result == expected
    gradient = jax.jit(jax.grad(run))(data)
    assert gradient.dtype == dtype
    np.testing.assert_array_equal(gradient.reshape(4, 4), np.eye(4))


@pytest.mark.usefixtures("checked_trace_route")
def test_tensortrace_nonunit_coefficient_promotes_float16_storage():
    half = space(SU2Irrep, {1: 1})
    tensor = TensorMap(
        hom((half,), (half,)),
        jnp.asarray([3], dtype=jnp.float16),
    )

    result = tensortrace(tensor, axes=((0,), (1,)), output=((), ()))

    assert result.storage.data.dtype == jnp.float32
    assert_allclose(scalar(result), jnp.asarray(6, dtype=jnp.float32))


def test_tensortrace_su2_scalar_source_gradient(checked_trace_route):
    half = space(SU2Irrep, {1: 1})
    target = hom((half,), (half,))

    def run(data):
        return tensortrace(TensorMap(target, data), axes=((0,), (1,)),
                           output=((), ())).storage.data.sum()

    source = jnp.ones(1)
    np.testing.assert_allclose(jax.jit(jax.grad(run))(source), [run(source)], rtol=1e-6)


# Explicit contraction order.
def test_contract_custom_order_matches_reference():
    a = space(U1Irrep, {0: 5})
    x = space(U1Irrep, {0: 2})
    y = space(U1Irrep, {0: 3})
    b = space(U1Irrep, {0: 2})
    left = _tensor(hom((a,), (x,)))
    middle = _tensor(hom((x,), (y,)))
    right = _tensor(hom((y,), (b,)))

    result = contract(
        idx(left, "a,x"),
        idx(middle, "x,y"),
        idx(right, "y,b"),
        output=("a", "b"),
        order=["y", "x"],
    )
    expected = left @ (middle @ right)

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


# Named-index frontend.
def test_idx_and_output_forms_normalize_labels_and_empty_groups():
    factor = space(U1Irrep, {0: 1})
    tensor = _tensor(hom((factor, factor), (factor,)))

    indexed_result = contract(
        idx(tensor, " left, β,\n env "),
        output=(" β ", " env, left "),
    )
    tuple_result = contract(
        (tensor, "left,β,env"),
        output=" β ; env, left ",
    )
    expected = tensortrace(
        tensor,
        axes=((), ()),
        output=((1,), (2, 0)),
    )

    assert indexed_result.space == expected.space
    assert tuple_result.space == expected.space
    assert_allclose(indexed_result.storage.data, expected.storage.data)
    assert_allclose(tuple_result.storage.data, expected.storage.data)

    rank_zero = tensortrace(
        _tensor(hom((factor,), (factor,))),
        axes=((0,), (1,)),
        output=((), ()),
    )
    empty_string_result = contract(idx(rank_zero, " \n "), output=";")
    empty_tuple_result = contract((rank_zero, ""), output=("", ""))

    assert empty_string_result.space == rank_zero.space
    assert empty_tuple_result.space == rank_zero.space
    assert_allclose(empty_string_result.storage.data, rank_zero.storage.data)
    assert_allclose(empty_tuple_result.storage.data, rank_zero.storage.data)


@pytest.mark.parametrize(
    ("labels", "match"),
    [
        ("1a", "invalid label"),
        ("a b", "invalid label"),
        ("a,,b", "invalid label"),
        ("[a]", "invalid label"),
    ],
)
def test_idx_rejects_invalid_labels(labels, match):
    factor = space(U1Irrep, {0: 1})
    tensor = _tensor(hom((factor,), ()))

    with pytest.raises(ValueError, match=match):
        idx(tensor, labels)


def test_idx_rejects_non_string_labels():
    factor = space(U1Irrep, {0: 1})
    tensor = _tensor(hom((factor,), ()))

    with pytest.raises(TypeError, match="labels.*string"):
        idx(tensor, None)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    "output",
    [None, ("a",), (["a"], "b")],
)
def test_contract_rejects_invalid_output_structure(output):
    factor = space(U1Irrep, {0: 1})
    tensor = _tensor(hom((factor,), ()))

    with pytest.raises(TypeError, match="output.*string"):
        contract(idx(tensor, "a"), output=output)


@pytest.mark.parametrize(
    ("output", "match"),
    [
        ("a,b", "exactly one"),
        ("a;b;c", "exactly one"),
        ("a b;c", "invalid label"),
        ("a,,b;c", "invalid label"),
    ],
)
def test_contract_rejects_invalid_output_strings(output, match):
    factor = space(U1Irrep, {0: 1})
    tensor = _tensor(hom((factor,), ()))

    with pytest.raises(ValueError, match=match):
        contract(idx(tensor, "a"), output=output)


@pytest.mark.parametrize(
    ("order", "error", "match"),
    [
        ("x", TypeError, "order.*tuple or list"),
        ((1,), TypeError, "order.*only strings"),
        (("x y",), ValueError, "invalid label"),
        ((), ValueError, "every contracted label"),
        (("x", "x"), ValueError, "every contracted label"),
        (("x", "unknown"), ValueError, "every contracted label"),
    ],
)
def test_contract_rejects_invalid_order(order, error, match):
    factor = space(U1Irrep, {0: 1})
    left = _tensor(hom((factor,), (factor,)))
    right = _tensor(hom((factor,), (factor,)))

    with pytest.raises(error, match=match):
        contract(
            idx(left, "a,x"),
            idx(right, "x,b"),
            output=("a", "b"),
            order=order,
        )


def test_contract_rejects_missing_or_non_tensor_operands():
    factor = space(U1Irrep, {0: 1})
    tensor = _tensor(hom((factor,), (factor,)))

    with pytest.raises(ValueError, match="at least one operand"):
        contract(output=("", ""))
    with pytest.raises(TypeError, match="idx.*tuple"):
        contract(tensor, output=("a", "a"))  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="TensorMap"):
        idx(object(), "")  # pyright: ignore[reportArgumentType]


def test_contract_rejects_invalid_tuple_operands():
    factor = space(U1Irrep, {0: 1})
    tensor = _tensor(hom((factor,), (factor,)))

    for operand in ((tensor,), (tensor, "a,b", False, False), [tensor, "a,b"]):
        with pytest.raises(TypeError, match="idx.*tuple"):
            contract(operand, output="a;b")  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="TensorMap"):
        contract((object(), "a,b"), output="a;b")  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="labels.*string"):
        contract((tensor, ("a", "b")), output="a;b")  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="conjugate.*bool"):
        contract((tensor, "a,b", 1), output="a;b")  # pyright: ignore[reportArgumentType]


def test_idx_rejects_invalid_conjugation_metadata():
    factor = space(U1Irrep, {0: 1})
    tensor = _tensor(hom((factor,), (factor,)))

    with pytest.raises(TypeError, match="conjugate.*bool"):
        idx(tensor, "a,b", conjugate=1)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("labels", "output", "match"),
    [
        ("a", ("a", ""), "one label per tensor index"),
        ("a,b", ("a", ""), "contracted label 'b'.*exactly twice"),
        ("a,b", ("a,a", "b"), "output label.*exactly once"),
        ("a,b", ("unknown", "a"), "output label 'unknown'.*exactly once"),
        ("a,a,b", ("a,b", ""), "output label 'a'.*exactly once"),
        ("a,a,a", ("", ""), "contracted label 'a'.*exactly twice"),
    ],
)
def test_contract_rejects_invalid_label_coverage(labels, output, match):
    factor = space(U1Irrep, {0: 1})
    rank_two = _tensor(hom((factor,), (factor,)))
    rank_three = _tensor(hom((factor, factor, factor), ()))
    tensor = rank_three if len(labels.split(",")) == 3 else rank_two

    with pytest.raises(ValueError, match=match):
        contract(idx(tensor, labels), output=output)


def test_contract_rejects_non_dual_self_trace_before_storage_access():
    one = space(U1Irrep, {1: 1})
    two = space(U1Irrep, {2: 1})
    tensor = _metadata_only_tensor(hom((one,), (two,)))

    with pytest.raises(ValueError, match="label 'x'.*dual-compatible"):
        contract(idx(tensor, "x,x"), output=("", ""))


def test_contract_validates_later_edge_before_any_storage_access():
    neutral = space(U1Irrep, {0: 1})
    one = space(U1Irrep, {1: 1})
    two = space(U1Irrep, {2: 1})
    first = _metadata_only_tensor(hom((neutral,), (neutral,)))
    second = _metadata_only_tensor(hom((neutral,), (one,)))
    third = _metadata_only_tensor(hom((two,), (neutral,)))

    with pytest.raises(ValueError, match="label 'bad'.*dual-compatible"):
        contract(
            idx(first, "a,x"),
            idx(second, "x,bad"),
            idx(third, "bad,c"),
            output=("a", "c"),
        )


def test_contract_rejects_sector_family_mismatch_for_disconnected_network():
    u1 = space(U1Irrep, {0: 1})
    z2 = space(Z2Irrep, {0: 1})
    first = _metadata_only_tensor(hom((u1,), ()))
    second = _metadata_only_tensor(hom((z2,), ()))

    with pytest.raises(ValueError, match="same sector family"):
        contract(
            idx(first, "a"),
            idx(second, "b"),
            output=("a,b", ""),
        )


def test_contract_single_tensor_permutation_and_repartition():
    a = space(U1Irrep, {0: 2})
    b = space(U1Irrep, {0: 3})
    c = space(U1Irrep, {0: 4})
    tensor = _tensor(hom((a, b), (c,)))

    result = contract(idx(tensor, "a,b,c"), output=("c", "b,a"))
    expected = tensortrace(
        tensor,
        axes=((), ()),
        output=((2,), (1, 0)),
    )

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


def test_contract_single_tensor_conjugate_matches_adjoint():
    a = space(U1Irrep, {0: 2})
    b = space(U1Irrep, {0: 3})
    tensor = _tensor(hom((a,), (b,)), jnp.complex64)

    result = contract(
        idx(tensor, "a,b", conjugate=True),
        output=("b", "a"),
    )
    expected = tensor.adjoint()

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


def test_contract_self_trace_after_conjugation_uses_effective_partition():
    a = space(U1Irrep, {0: 2})
    b = space(U1Irrep, {0: 3})
    x = space(U1Irrep, {0: 4})
    tensor = _tensor(hom((a, x), (b, x)), jnp.complex64)

    result = contract(
        idx(tensor, "a,x,b,x", conjugate=True),
        output=("b", "a"),
    )
    expected = tensortrace(
        tensor,
        axes=((1,), (3,)),
        output=((2,), (0,)),
        conjugate=True,
    )

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


def test_contract_single_tensor_trace_matches_primitive():
    a = space(U1Irrep, {0: 2})
    x = space(U1Irrep, {0: 3})
    tensor = _tensor(hom((a, x), (a, x)))

    result = contract(
        idx(tensor, "a,x,a,x"),
        output=("", ""),
        order=("a", "x"),
    )
    expected = tensortrace(
        tensor,
        axes=((0, 1), (2, 3)),
        output=((), ()),
    )

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


def test_contract_two_tensors_matches_binary_primitive():
    a = space(U1Irrep, {0: 2})
    x = space(U1Irrep, {0: 3})
    b = space(U1Irrep, {0: 4})
    left = _tensor(hom((a,), (x,)))
    right = _tensor(hom((x,), (b,)))

    result = contract(
        (left, "a,x"),
        idx(right, "x,b"),
        output="a;b",
    )
    expected = tensorcontract(
        left,
        right,
        axes=((1,), (0,)),
        output=(((0, 0),), ((1, 1),)),
    )

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


@pytest.mark.parametrize("dtype", [jnp.int8, jnp.float16, jnp.bfloat16])
def test_contract_final_layout_preserves_narrow_product_before_recoupling(dtype):
    # Reversing the operands to match the requested layout would promote both
    # inputs to float32 before the product instead of recoupling its result.
    with jax.default_device(jax.devices("cpu")[0]):
        factor = space(SU2Irrep, {0: 2, 1: 2})
        bond = space(SU2Irrep, {0: 1})
        left = _tensor(hom((factor, factor), (bond,)), dtype)
        right = _tensor(hom((bond,), (factor, factor)), dtype)
        scale = 7 if dtype == jnp.int8 else 7.1
        left = TensorMap(left.space, left.storage.data * jnp.asarray(scale, dtype=dtype))
        expected = permute(left @ right, ((2, 3), (0, 1)))
        result = contract((left, "a,b,x"), (right, "x,c,d"), output="c,d;a,b")
        direct = tensorcontract(
            left, right, axes=((2,), (0,)), output=(((1, 1), (1, 2)), ((0, 0), (0, 1))),
        )
        third = _tensor(hom((factor.dual(), factor.dual()), (bond,)))
        sequential = contract((left @ right, "a,b,c,d"), (third, "a,b,y"), output="c,d;y")
        network = contract(
            (left, "a,b,x"), (right, "x,c,d"), (third, "a,b,y"),
            output="c,d;y", order=["x", "a", "b"],
        )
    assert network.space == sequential.space
    assert_allclose(network.storage.data, sequential.storage.data)
    assert direct.space == expected.space
    assert direct.dtype == expected.dtype
    assert_allclose(direct.storage.data, expected.storage.data)
    assert result.space == expected.space
    assert result.dtype == expected.dtype
    assert_allclose(result.storage.data, expected.storage.data)


def test_contract_binary_conjugation_matches_primitive():
    a = space(U1Irrep, {0: 2})
    x = space(U1Irrep, {0: 3})
    b = space(U1Irrep, {0: 4})
    left = _tensor(hom((x,), (a,)), jnp.complex64)
    right = _tensor(hom((x,), (b,)), jnp.complex64)

    result = contract(
        (left, "x,a", True),
        (right, "x,b"),
        output=("a", "b"),
    )
    expected = tensorcontract(
        left,
        right,
        axes=((0,), (0,)),
        output=(((0, 1),), ((1, 1),)),
        conjugate=(True, False),
    )

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


def test_contract_multiple_shared_labels_matches_binary_primitive():
    a = space(U1Irrep, {0: 2})
    x = space(U1Irrep, {0: 3})
    y = space(U1Irrep, {0: 4})
    b = space(U1Irrep, {0: 5})
    left = _tensor(hom((a,), (x, y)))
    right = _tensor(hom((x, y), (b,)))
    result = contract(
        idx(left, "a,x,y"),
        idx(right, "x,y,b"),
        output=("a", "b"),
        order=("y", "x"),
    )
    expected = tensorcontract(
        left,
        right,
        axes=((1, 2), (0, 1)),
        output=(((0, 0),), ((1, 2),)),
    )

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


def test_contract_three_tensors_matches_sequential_composition():
    a = space(U1Irrep, {0: 2})
    x = space(U1Irrep, {0: 3})
    y = space(U1Irrep, {0: 4})
    b = space(U1Irrep, {0: 5})
    tensors = (
        _tensor(hom((a,), (x,))),
        _tensor(hom((x,), (y,))),
        _tensor(hom((y,), (b,))),
    )
    result = contract(
        idx(tensors[0], "a,x"),
        idx(tensors[1], "x,y"),
        idx(tensors[2], "y,b"),
        output=("a", "b"),
    )
    expected = tensors[0] @ tensors[1] @ tensors[2]

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


def test_contract_disconnected_network_uses_tensor_product():
    a = space(U1Irrep, {0: 2})
    b = space(U1Irrep, {0: 3})
    first = _tensor(hom((a,), ()))
    second = _tensor(hom((b,), ()))

    result = contract(
        idx(first, "a"),
        idx(second, "b"),
        output=("b", "a"),
        order=(),
    )
    expected = tensorcontract(
        first,
        second,
        axes=((), ()),
        output=(((1, 0),), ((0, 0),)),
    )

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


@pytest.mark.parametrize(
    ("sector_type", "sector"),
    [
        pytest.param(SU2Irrep, 1, id="su2"),
        pytest.param(
            FermionParityU1SU2Irrep,
            (1, 0, 1),
            id="fermion-parity-u1-su2",
        ),
    ],
)
def test_contract_composition_supports_additional_sector_families(
    sector_type,
    sector,
):
    factor = space(sector_type, {sector: 1})
    left = _tensor(hom((factor,), (factor,)))
    right = _tensor(hom((factor,), (factor,)))

    result = contract(
        idx(left, "a,x"),
        idx(right, "x,b"),
        output=("a", "b"),
    )
    expected = left @ right

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


def test_ncon_default_and_explicit_output_match_named_contract():
    a = space(U1Irrep, {0: 2})
    x = space(U1Irrep, {0: 3})
    b = space(U1Irrep, {0: 4})
    left = _tensor(hom((a,), (x,)))
    right = _tensor(hom((x,), (b,)))

    default_result = ncon(
        [left, right],
        [[-1, 1], [1, -2]],
    )
    default_expected = contract(
        idx(left, "a,x"),
        idx(right, "x,b"),
        output=("a", "b"),
    )
    explicit_result = ncon(
        (left, right),
        ((-1, 1), (1, -2)),
        output=[[-2], [-1]],
    )
    explicit_expected = contract(
        idx(left, "a,x"),
        idx(right, "x,b"),
        output=("b", "a"),
    )

    assert default_result.space == default_expected.space
    assert explicit_result.space == explicit_expected.space
    assert_allclose(default_result.storage.data, default_expected.storage.data)
    assert_allclose(explicit_result.storage.data, explicit_expected.storage.data)


def test_ncon_default_output_sorts_negative_labels_within_each_side():
    first = space(U1Irrep, {0: 2})
    second = space(U1Irrep, {0: 3})
    third = space(U1Irrep, {0: 4})
    tensor = _tensor(hom((first, second), (third,)))

    result = ncon((tensor,), ((-3, -1, -2),))
    expected = contract(
        idx(tensor, "first,second,third"),
        output=("second,first", "third"),
    )

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


def test_ncon_custom_order_contracts_all_shared_labels_together(monkeypatch):
    import tensor0.operations.contractions.index_notation as notation

    def unexpected_trace(*args, **kwargs):
        pytest.fail("operands without self-traces should pass directly to the contraction")

    monkeypatch.setattr(notation, "tensortrace", unexpected_trace)
    a = space(U1Irrep, {0: 2})
    x = space(U1Irrep, {0: 3})
    y = space(U1Irrep, {0: 4})
    b = space(U1Irrep, {0: 5})
    left = _tensor(hom((a,), (x, y)))
    right = _tensor(hom((x, y), (b,)))

    result = ncon(
        (left, right),
        ((-1, 1, 2), (1, 2, -2)),
        order=[2, 1],
    )
    expected = tensorcontract(
        left,
        right,
        axes=((1, 2), (0, 1)),
        output=(((0, 0),), ((1, 2),)),
    )

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


def test_ncon_self_trace_conjugation_consumes_order_label():
    a = space(U1Irrep, {0: 2})
    b = space(U1Irrep, {0: 3})
    x = space(U1Irrep, {0: 4})
    tensor = _tensor(hom((a, x), (b, x)), jnp.complex64)

    result = ncon(
        (tensor,),
        ((-1, 1, -2, 1),),
        conjugate=(True,),
        order=(1,),
    )
    expected = contract(
        idx(tensor, "a,x,b,x", conjugate=True),
        output=("b", "a"),
    )

    assert result.space == expected.space
    assert_allclose(result.storage.data, expected.storage.data)


def test_ncon_empty_order_disconnected_and_rank_zero_networks():
    a = space(U1Irrep, {0: 2})
    b = space(U1Irrep, {0: 3})
    tensor = _tensor(hom((a,), (b,)))

    copied = ncon((tensor,), ((-1, -2),), order=())
    assert copied.space == tensor.space
    assert_allclose(copied.storage.data, tensor.storage.data)

    first = _tensor(hom((a,), ()))
    second = _tensor(hom((b,), ()))
    disconnected = ncon(
        (first, second),
        ((-1,), (-2,)),
    )
    disconnected_expected = contract(
        idx(first, "a"),
        idx(second, "b"),
        output=("a,b", ""),
    )
    assert disconnected.space == disconnected_expected.space
    assert_allclose(
        disconnected.storage.data,
        disconnected_expected.storage.data,
    )

    factor = space(U1Irrep, {0: 2})
    left = _tensor(hom((factor,), (factor,)))
    right = _tensor(hom((factor,), (factor,)))
    rank_zero = ncon(
        (left, right),
        ((1, 2), (2, 1)),
        order=(1, 2),
    )
    rank_zero_expected = contract(
        idx(left, "x,y"),
        idx(right, "y,x"),
        output=("", ""),
    )
    assert rank_zero.numind == 0
    assert rank_zero.space == rank_zero_expected.space
    assert_allclose(rank_zero.storage.data, rank_zero_expected.storage.data)


def test_ncon_rejects_invalid_containers_labels_and_conjugation():
    factor = space(U1Irrep, {0: 1})
    tensor = _tensor(hom((factor,), (factor,)))

    with pytest.raises(TypeError, match="tensors.*tuple or list"):
        ncon(tensor, ((-1, -2),))  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="labels.*tuple or list"):
        ncon((tensor,), object())  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="at least one tensor"):
        ncon((), ())
    with pytest.raises(ValueError, match="same length"):
        ncon((tensor,), ())
    with pytest.raises(TypeError, match="TensorMap"):
        ncon((object(),), ((-1, -2),))  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="labels for tensor 0.*tuple or list"):
        ncon((tensor,), ("-1,-2",))  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="only integers"):
        ncon((tensor,), ((True, -2),))
    with pytest.raises(ValueError, match="label 0"):
        ncon((tensor,), ((0, -1),))
    with pytest.raises(ValueError, match="visible rank"):
        ncon((tensor,), ((-1,),))
    with pytest.raises(TypeError, match="conjugate.*tuple or list"):
        ncon((tensor,), ((-1, -2),), conjugate=True)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="number of tensors"):
        ncon((tensor,), ((-1, -2),), conjugate=())
    with pytest.raises(TypeError, match="only bool"):
        ncon((tensor,), ((-1, -2),), conjugate=(0,))  # pyright: ignore[reportArgumentType]


def test_ncon_rejects_invalid_occurrences_order_and_output():
    factor = space(U1Irrep, {0: 1})
    tensor = _tensor(hom((factor,), (factor,)))
    left = _tensor(hom((factor,), (factor,)))
    right = _tensor(hom((factor,), (factor,)))
    tensors = (left, right)
    labels = ((-1, 1), (1, -2))

    with pytest.raises(ValueError, match="positive label 1.*twice"):
        ncon((tensor,), ((-1, 1),))
    with pytest.raises(ValueError, match="negative label -1.*once"):
        ncon((tensor,), ((-1, -1),))
    with pytest.raises(ValueError, match="every positive label"):
        ncon(tensors, labels, order=())
    with pytest.raises(ValueError, match="only positive"):
        ncon(tensors, labels, order=(-1,))
    with pytest.raises(ValueError, match="every positive label"):
        ncon(tensors, labels, order=(1, 1))
    with pytest.raises(TypeError, match="output partitions"):
        ncon(tensors, labels, output=(-1, -2))  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="codomain and domain"):
        ncon(tensors, labels, output=((-1,),))  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="only negative"):
        ncon(tensors, labels, output=((1,), (-2,)))
    with pytest.raises(ValueError, match="every negative label"):
        ncon(tensors, labels, output=((-1,), ()))


def test_ncon_validates_complete_network_before_storage_access():
    neutral = space(U1Irrep, {0: 1})
    one = space(U1Irrep, {1: 1})
    two = space(U1Irrep, {2: 1})
    first = _metadata_only_tensor(hom((neutral,), (neutral,)))
    second = _metadata_only_tensor(hom((neutral,), (one,)))
    third = _metadata_only_tensor(hom((two,), (neutral,)))

    with pytest.raises(ValueError, match="label 2.*dual-compatible"):
        ncon(
            (first, second, third),
            ((-1, 1), (1, 2), (2, -2)),
        )

    u1 = space(U1Irrep, {0: 1})
    z2 = space(Z2Irrep, {0: 1})
    u1_tensor = _metadata_only_tensor(hom((u1,), ()))
    z2_tensor = _metadata_only_tensor(hom((z2,), ()))
    with pytest.raises(ValueError, match="same sector family"):
        ncon(
            (u1_tensor, z2_tensor),
            ((-1,), (-2,)),
        )


def _trivial_contract_dense_oracle(
    left,
    right,
    *,
    axes,
    output,
    conjugate=(False, False),
):
    left_value = jnp.conj(left) if conjugate[0] else left
    right_value = jnp.conj(right) if conjugate[1] else right
    value = jnp.tensordot(left_value, right_value, axes=axes)
    left_contracted = set(axes[0])
    right_contracted = set(axes[1])
    canonical_refs = tuple(
        (0, axis) for axis in range(left.ndim) if axis not in left_contracted
    ) + tuple(
        (1, axis) for axis in range(right.ndim) if axis not in right_contracted
    )
    canonical_positions = {
        ref: position for position, ref in enumerate(canonical_refs)
    }
    permutation = tuple(
        canonical_positions[ref] for group in output for ref in group
    )
    return jnp.transpose(value, permutation)


def _forced_generic_trivial_tensorcontract(
    monkeypatch,
    left,
    right,
    **arguments,
):
    with monkeypatch.context() as context:
        context.setattr(
            contractions,
            "sector_spec",
            lambda _space: U1Irrep,
        )
        return tensorcontract(left, right, **arguments)


def _trivial_partial_contraction_case(
    conjugate=(False, False),
    *,
    contracted_dim=3,
    left_dtype=jnp.complex64,
    right_dtype=jnp.complex64,
):
    left_factors = (
        ComplexSpace(2),
        ComplexSpace(contracted_dim, dual=True),
        ComplexSpace(4),
    )
    contracted_right = (
        left_factors[1].dual()
        if conjugate[0] == conjugate[1]
        else left_factors[1]
    )
    right_factors = (
        contracted_right,
        ComplexSpace(5, dual=True),
        ComplexSpace(6),
    )
    left_space = hom(left_factors[:2], left_factors[2:])
    right_space = hom(right_factors[:2], right_factors[2:])
    left_values = jnp.arange(
        2 * contracted_dim * 4,
        dtype=jnp.float32,
    ).reshape(2, contracted_dim, 4)
    right_values = jnp.arange(
        contracted_dim * 5 * 6,
        dtype=jnp.float32,
    ).reshape(contracted_dim, 5, 6)
    if jnp.issubdtype(left_dtype, jnp.complexfloating):
        left_values = left_values * (1.0 + 0.25j)
    if jnp.issubdtype(right_dtype, jnp.complexfloating):
        right_values = right_values * (1.0 - 0.5j)
    left_values = left_values.astype(left_dtype)
    right_values = right_values.astype(right_dtype)
    arguments = {
        "axes": ((1,), (0,)),
        "output": (((1, 2), (0, 0)), ((1, 1), (0, 2))),
        "conjugate": conjugate,
    }
    return (
        TensorMap(left_space, left_values.reshape(-1)),
        TensorMap(right_space, right_values.reshape(-1)),
        left_values,
        right_values,
        arguments,
    )


@pytest.mark.parametrize(
    "conjugate",
    [(False, False), (False, True), (True, False), (True, True)],
    ids=["neither", "right", "left", "both"],
)
def test_trivial_tensorcontract_partial_conjugation_duals_and_output_order_match_generic(
    conjugate,
    monkeypatch,
):
    left, right, left_dense, right_dense, arguments = (
        _trivial_partial_contraction_case(conjugate)
    )

    result = tensorcontract(left, right, **arguments)
    generic = _forced_generic_trivial_tensorcontract(
        monkeypatch,
        left,
        right,
        **arguments,
    )
    expected = _trivial_contract_dense_oracle(
        left_dense,
        right_dense,
        **arguments,
    )

    assert result.space == generic.space
    assert result.storage.data.dtype == generic.storage.data.dtype
    assert jnp.allclose(result.storage.data, generic.storage.data)
    assert jnp.allclose(to_dense(result), expected)


def test_trivial_tensorcontract_disconnected_full_and_rank_zero_match_generic(
    monkeypatch,
):
    left_vector = from_dense(
        hom((ComplexSpace(2),), ()),
        jnp.asarray([2.0, 3.0], dtype=jnp.float32),
    )
    right_vector = from_dense(
        hom((), (ComplexSpace(3),)),
        jnp.asarray([5.0, 7.0, 11.0], dtype=jnp.float32),
    )
    disconnected_arguments = {
        "axes": ((), ()),
        "output": (((1, 0),), ((0, 0),)),
    }
    disconnected = tensorcontract(
        left_vector,
        right_vector,
        **disconnected_arguments,
    )
    disconnected_generic = _forced_generic_trivial_tensorcontract(
        monkeypatch,
        left_vector,
        right_vector,
        **disconnected_arguments,
    )

    a = ComplexSpace(2)
    x = ComplexSpace(3)
    left_matrix = from_dense(
        hom((a,), (x,)),
        jnp.arange(6, dtype=jnp.float32).reshape(2, 3),
    )
    right_matrix = from_dense(
        hom((x,), (a,)),
        jnp.arange(6, dtype=jnp.float32).reshape(3, 2),
    )
    full_arguments = {
        "axes": ((0, 1), (1, 0)),
        "output": ((), ()),
    }
    full = tensorcontract(left_matrix, right_matrix, **full_arguments)
    full_generic = _forced_generic_trivial_tensorcontract(
        monkeypatch,
        left_matrix,
        right_matrix,
        **full_arguments,
    )

    scalar_space = hom((), (), sector_type=Trivial)
    left_scalar = TensorMap(scalar_space, jnp.asarray([2.0], dtype=jnp.float32))
    right_scalar = TensorMap(scalar_space, jnp.asarray([3.0], dtype=jnp.float32))
    scalar_result = tensorcontract(
        left_scalar,
        right_scalar,
        axes=((), ()),
        output=((), ()),
    )
    scalar_generic = _forced_generic_trivial_tensorcontract(
        monkeypatch,
        left_scalar,
        right_scalar,
        axes=((), ()),
        output=((), ()),
    )

    assert disconnected.space == disconnected_generic.space
    assert jnp.array_equal(
        disconnected.storage.data,
        disconnected_generic.storage.data,
    )
    assert jnp.array_equal(
        to_dense(disconnected),
        jnp.outer(
            to_dense(right_vector),
            to_dense(left_vector),
        ),
    )
    assert full.numind == full_generic.numind == 0
    assert jnp.array_equal(full.storage.data, full_generic.storage.data)
    assert jnp.array_equal(scalar_result.storage.data, scalar_generic.storage.data)
    assert jnp.array_equal(scalar(scalar_result), jnp.asarray(6.0))


@pytest.mark.parametrize(
    ("left_dtype", "right_dtype"),
    [
        (jnp.bool_, jnp.bool_),
        (jnp.int8, jnp.int8),
        (jnp.uint8, jnp.uint8),
        (jnp.int8, jnp.uint8),
        (jnp.float16, jnp.float32),
        (jnp.float32, jnp.complex64),
    ],
    ids=[
        "bool",
        "int8-overflow",
        "uint8-overflow",
        "mixed-narrow-integer",
        "mixed-real",
        "real-complex",
    ],
)
def test_trivial_tensorcontract_matches_generic_narrow_dtype_and_promotion(
    left_dtype,
    right_dtype,
    monkeypatch,
):
    left, right, _left_dense, _right_dense, arguments = (
        _trivial_partial_contraction_case(
            left_dtype=left_dtype,
            right_dtype=right_dtype,
        )
    )
    left_values = jnp.arange(1, left.dim + 1, dtype=jnp.int32)
    right_values = jnp.arange(1, right.dim + 1, dtype=jnp.int32)
    if left_dtype == jnp.bool_:
        left_values = left_values % 2
    elif left_dtype == jnp.int8:
        left_values = left_values * 100
    elif left_dtype == jnp.uint8:
        left_values = left_values * 250
    if right_dtype == jnp.bool_:
        right_values = right_values % 2
    elif right_dtype == jnp.int8:
        right_values = right_values * 100
    elif right_dtype == jnp.uint8:
        right_values = right_values * 250
    left = TensorMap(left.space, left_values.astype(left_dtype))
    right = TensorMap(right.space, right_values.astype(right_dtype))

    result = tensorcontract(left, right, **arguments)
    generic = _forced_generic_trivial_tensorcontract(
        monkeypatch,
        left,
        right,
        **arguments,
    )

    assert result.storage.data.dtype == generic.storage.data.dtype
    assert result.storage.data.dtype == jnp.result_type(
        left.storage.data,
        right.storage.data,
    )
    assert jnp.array_equal(result.storage.data, generic.storage.data)


@pytest.mark.parametrize(
    "conjugate",
    [(False, False), (False, True), (True, False), (True, True)],
    ids=["neither", "right", "left", "both"],
)
def test_trivial_tensorcontract_zero_contracted_dimension_matches_generic(
    conjugate,
    monkeypatch,
):
    left, right, _left_dense, _right_dense, arguments = (
        _trivial_partial_contraction_case(
            conjugate,
            contracted_dim=0,
        )
    )

    result = tensorcontract(left, right, **arguments)
    generic = _forced_generic_trivial_tensorcontract(
        monkeypatch,
        left,
        right,
        **arguments,
    )

    assert result.space == generic.space
    assert result.storage.data.shape == generic.storage.data.shape == (240,)
    assert result.storage.data.dtype == generic.storage.data.dtype
    assert jnp.array_equal(result.storage.data, generic.storage.data)


@pytest.mark.parametrize(
    "conjugate",
    [(False, False), (False, True), (True, False), (True, True)],
    ids=["neither", "right", "left", "both"],
)
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.complex64, jnp.int8])
def test_trivial_tensorcontract_zero_uncontracted_output_matches_generic_dtype(
    dtype,
    conjugate,
    monkeypatch,
):
    contracted = ComplexSpace(3, dual=True)
    contracted_right = (
        contracted.dual()
        if conjugate[0] == conjugate[1]
        else contracted
    )
    left_space = hom(
        (ComplexSpace(0), contracted),
        (ComplexSpace(4),),
    )
    right_space = hom(
        (contracted_right, ComplexSpace(5, dual=True)),
        (ComplexSpace(6),),
    )
    left = TensorMap(left_space, jnp.zeros((0,), dtype=dtype))
    right = TensorMap(
        right_space,
        jnp.arange(90, dtype=dtype),
    )
    arguments = {
        "axes": ((1,), (0,)),
        "output": (((1, 2), (0, 0)), ((1, 1), (0, 2))),
        "conjugate": conjugate,
    }

    result = tensorcontract(left, right, **arguments)
    generic = _forced_generic_trivial_tensorcontract(
        monkeypatch,
        left,
        right,
        **arguments,
    )

    assert result.space == generic.space
    assert result.dims == generic.dims == (6, 0, 5, 4)
    assert result.storage.data.shape == generic.storage.data.shape == (0,)
    assert result.storage.data.dtype == generic.storage.data.dtype
    assert result.storage.data.dtype == dtype
    assert jnp.array_equal(result.storage.data, generic.storage.data)


def test_trivial_tensorcontract_validation_precedes_numerical_fast_path(
    monkeypatch,
):
    left, right, _left_dense, _right_dense, arguments = (
        _trivial_partial_contraction_case()
    )

    def explode(*_args, **_kwargs):
        raise AssertionError("invalid contraction must not enter numerical execution")

    monkeypatch.setattr(
        contractions,
        "_trivial_tensorcontract_validated",
        explode,
    )
    invalid_coverage = dict(arguments)
    invalid_coverage["output"] = ((), arguments["output"][1])
    invalid_conjugate = dict(arguments)
    invalid_conjugate["conjugate"] = (False, 0)

    with pytest.raises(ValueError, match="exactly once"):
        tensorcontract(left, right, **invalid_coverage)
    with pytest.raises(TypeError, match="conjugate entries must be bool"):
        tensorcontract(left, right, **invalid_conjugate)

    mismatched = TensorMap(
        hom((ComplexSpace(4), ComplexSpace(5)), (ComplexSpace(6),)),
        jnp.zeros((120,), dtype=jnp.float32),
    )
    with pytest.raises(ValueError, match="contracted axes must be dual-compatible"):
        tensorcontract(left, mismatched, **arguments)


def test_trivial_tensorcontract_jit_vmap_and_grad_match_direct_tensordot():
    left, right, _left_dense, _right_dense, arguments = (
        _trivial_partial_contraction_case(
            left_dtype=jnp.float32,
            right_dtype=jnp.float32,
        )
    )

    def run(left_data, right_data):
        return tensorcontract(
            TensorMap(left.space, left_data),
            TensorMap(right.space, right_data),
            **arguments,
        ).storage.data

    def oracle(left_data, right_data):
        value = _trivial_contract_dense_oracle(
            left_data.reshape(left.dims),
            right_data.reshape(right.dims),
            **arguments,
        )
        return value.reshape(-1)

    compiled = jax.jit(run)
    actual = compiled(left.storage.data, right.storage.data)
    expected = oracle(left.storage.data, right.storage.data)
    left_batch = jnp.stack((left.storage.data, left.storage.data + 1))
    right_batch = jnp.stack((right.storage.data, right.storage.data + 1))
    actual_batch = jax.vmap(run)(left_batch, right_batch)
    expected_batch = jax.vmap(oracle)(left_batch, right_batch)
    actual_gradients = jax.grad(
        lambda left_data, right_data: jnp.sum(run(left_data, right_data) ** 2),
        argnums=(0, 1),
    )(left.storage.data, right.storage.data)
    expected_gradients = jax.grad(
        lambda left_data, right_data: jnp.sum(
            oracle(left_data, right_data) ** 2,
        ),
        argnums=(0, 1),
    )(left.storage.data, right.storage.data)

    assert jnp.array_equal(actual, expected)
    assert jnp.array_equal(actual_batch, expected_batch)
    assert all(
        jnp.array_equal(actual_gradient, expected_gradient)
        for actual_gradient, expected_gradient in zip(
            actual_gradients,
            expected_gradients,
            strict=True,
        )
    )


@pytest.mark.parametrize(
    "conjugate",
    [(False, False), (False, True), (True, False), (True, True)],
    ids=["neither", "right", "left", "both"],
)
def test_trivial_tensorcontract_complex_conjugate_jitted_grad_matches_oracle(
    conjugate,
):
    left, right, _left_dense, _right_dense, arguments = (
        _trivial_partial_contraction_case(conjugate)
    )

    def result(left_data, right_data):
        return tensorcontract(
            TensorMap(left.space, left_data),
            TensorMap(right.space, right_data),
            **arguments,
        ).storage.data

    def oracle(left_data, right_data):
        return _trivial_contract_dense_oracle(
            left_data.reshape(left.dims),
            right_data.reshape(right.dims),
            **arguments,
        ).reshape(-1)

    def squared_norm(function, left_data, right_data):
        value = function(left_data, right_data)
        return jnp.real(jnp.vdot(value, value))

    actual_gradients = jax.jit(
        jax.grad(
            lambda left_data, right_data: squared_norm(
                result,
                left_data,
                right_data,
            ),
            argnums=(0, 1),
        ),
    )(left.storage.data, right.storage.data)
    expected_gradients = jax.jit(
        jax.grad(
            lambda left_data, right_data: squared_norm(
                oracle,
                left_data,
                right_data,
            ),
            argnums=(0, 1),
        ),
    )(left.storage.data, right.storage.data)

    assert all(
        jnp.allclose(actual_gradient, expected_gradient)
        for actual_gradient, expected_gradient in zip(
            actual_gradients,
            expected_gradients,
            strict=True,
        )
    )


def test_trivial_contract_and_ncon_three_tensor_network_match_primitive_oracle():
    a = ComplexSpace(2)
    x = ComplexSpace(3)
    y = ComplexSpace(4)
    b = ComplexSpace(5)
    left_dense = jnp.arange(6, dtype=jnp.float32).reshape(2, 3)
    middle_dense = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    right_dense = jnp.arange(20, dtype=jnp.float32).reshape(4, 5)
    left = from_dense(hom((a,), (x,)), left_dense)
    middle = from_dense(hom((x,), (y,)), middle_dense)
    right = from_dense(hom((y,), (b,)), right_dense)

    named = contract(
        idx(left, "a,x"),
        idx(middle, "x,y"),
        idx(right, "y,b"),
        output=("a", "b"),
        order=("y", "x"),
    )
    integer_labeled = ncon(
        (left, middle, right),
        ((-1, 1), (1, 2), (2, -2)),
        order=(2, 1),
    )
    middle_right = tensorcontract(
        middle,
        right,
        axes=((1,), (0,)),
        output=(((0, 0),), ((1, 1),)),
    )
    primitive = tensorcontract(
        left,
        middle_right,
        axes=((1,), (0,)),
        output=(((0, 0),), ((1, 1),)),
    )
    expected = left_dense @ middle_dense @ right_dense

    assert named.space == integer_labeled.space == primitive.space
    assert jnp.array_equal(to_dense(named), expected)
    assert jnp.array_equal(to_dense(integer_labeled), expected)
    assert jnp.array_equal(to_dense(primitive), expected)


def test_trivial_tensorcontract_execution_bypasses_generic_metadata(monkeypatch):
    left, right, left_dense, right_dense, arguments = (
        _trivial_partial_contraction_case()
    )

    def explode(*_args, **_kwargs):
        raise AssertionError("Trivial contraction must not use generic execution")

    monkeypatch.setattr(contractions, "_treepermuter", explode)
    monkeypatch.setattr(contractions, "get_sectorstructure", explode)
    monkeypatch.setattr(contractions, "get_degeneracystructure", explode)
    monkeypatch.setattr(contractions, "permute", explode)
    monkeypatch.setattr(contractions, "twist", explode)
    monkeypatch.setattr(contractions, "_compose", explode)
    monkeypatch.setattr(TensorMap, "adjoint", explode)

    result = tensorcontract(left, right, **arguments)
    expected = _trivial_contract_dense_oracle(
        left_dense,
        right_dense,
        **arguments,
    )

    assert jnp.allclose(to_dense(result), expected)


def test_trivial_validated_tensorcontract_jaxpr_has_one_direct_dot():
    left, right, _left_dense, _right_dense, arguments = (
        _trivial_partial_contraction_case(
            left_dtype=jnp.float32,
            right_dtype=jnp.float32,
        )
    )
    destination = tensorcontract(left, right, **arguments).space

    equations = jax.make_jaxpr(
        lambda left_data, right_data: (
            contractions._trivial_tensorcontract_validated(
                TensorMap(left.space, left_data),
                TensorMap(right.space, right_data),
                destination,
                arguments["axes"],
                ((3, 0), (2, 1)),
                arguments["conjugate"],
            ).storage.data
        ),
    )(left.storage.data, right.storage.data).jaxpr.eqns
    primitives = Counter(equation.primitive.name for equation in equations)

    assert primitives["dot_general"] == 1
    assert not primitives.keys() & {
        "broadcast_in_dim",
        "mul",
        "scatter-add",
        "slice",
    }


def _trivial_trace_dense_oracle(
    dense,
    *,
    numout,
    axes,
    output,
    conjugate=False,
):
    rank = dense.ndim
    if conjugate:
        dense = jnp.transpose(
            jnp.conj(dense),
            tuple(range(numout, rank)) + tuple(range(numout)),
        )

        def map_axis(axis):
            return rank - numout + axis if axis < numout else axis - numout

        axes = tuple(tuple(map_axis(axis) for axis in group) for group in axes)
        output = tuple(tuple(map_axis(axis) for axis in group) for group in output)

    permutation = output[0] + axes[0] + output[1] + axes[1]
    value = jnp.transpose(dense, permutation)
    for trace_index in reversed(range(len(axes[0]))):
        value = jnp.trace(
            value,
            axis1=len(output[0]) + trace_index,
            axis2=value.ndim - 1,
        )
    return value


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
def test_trivial_tensortrace_matches_dense_oracle_for_multiple_pairs_and_output_order(
    dtype,
):
    factors = tuple(ComplexSpace(dim) for dim in (2, 3, 4, 5, 3, 4))
    target = hom(factors[:3], factors[3:])
    dense = jnp.arange(1440, dtype=jnp.float32).reshape(2, 3, 4, 5, 3, 4)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        dense = dense * (1.0 + 0.25j)
    dense = dense.astype(dtype)
    tensor = from_dense(target, dense)
    axes = ((1, 2), (4, 5))
    output = ((3,), (0,))

    result = tensortrace(tensor, axes=axes, output=output)
    expected = _trivial_trace_dense_oracle(
        dense,
        numout=target.numout,
        axes=axes,
        output=output,
    )

    assert result.space == hom((factors[3].dual(),), (factors[0].dual(),))
    assert result.storage.data.dtype == dtype
    assert jnp.array_equal(to_dense(result), expected)


def test_trivial_tensortrace_full_trace_returns_rank_zero_scalar():
    factor = ComplexSpace(3)
    dense = jnp.arange(9, dtype=jnp.float32).reshape(3, 3)
    tensor = from_dense(hom((factor,), (factor,)), dense)

    result = tensortrace(tensor, axes=((0,), (1,)), output=((), ()))

    assert result.numind == 0
    assert result.storage.data.shape == (1,)
    assert jnp.array_equal(scalar(result), jnp.trace(dense))


def test_trivial_tensortrace_conjugation_and_dual_output_partition_match_oracle():
    factors = (
        ComplexSpace(2),
        ComplexSpace(3, dual=True),
        ComplexSpace(4),
        ComplexSpace(3, dual=True),
    )
    target = hom(factors[:2], factors[2:])
    dense = (
        jnp.arange(72, dtype=jnp.float32).reshape(2, 3, 4, 3)
        * (1.0 + 0.5j)
    )
    axes = ((1,), (3,))
    output = ((2,), (0,))

    result = tensortrace(
        from_dense(target, dense),
        axes=axes,
        output=output,
        conjugate=True,
    )
    expected = _trivial_trace_dense_oracle(
        dense,
        numout=target.numout,
        axes=axes,
        output=output,
        conjugate=True,
    )

    assert result.space == hom((factors[2],), (factors[0],))
    assert jnp.array_equal(to_dense(result), expected)


@pytest.mark.parametrize("zero_position", (0, 1, 2))
def test_trivial_tensortrace_handles_every_zero_axis_position(zero_position):
    dimensions = [2, 3, 4, 3]
    dimensions[zero_position] = 0
    if zero_position == 1:
        dimensions[3] = 0
    elif zero_position == 3:
        dimensions[1] = 0
    factors = tuple(ComplexSpace(dim) for dim in dimensions)
    target = hom(factors[:2], factors[2:])
    dense = jnp.zeros(tuple(dimensions), dtype=jnp.float32)

    result = tensortrace(
        from_dense(target, dense),
        axes=((1,), (3,)),
        output=((0,), (2,)),
    )
    expected = _trivial_trace_dense_oracle(
        dense,
        numout=target.numout,
        axes=((1,), (3,)),
        output=((0,), (2,)),
    )

    assert to_dense(result).shape == (dimensions[0], dimensions[2])
    assert jnp.array_equal(to_dense(result), expected)


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.complex64, jnp.int8])
def test_trivial_zero_storage_conjugate_trace_matches_generic_dtype(
    dtype,
    monkeypatch,
):
    factors = (
        ComplexSpace(2),
        ComplexSpace(0),
        ComplexSpace(3),
        ComplexSpace(0),
    )
    target = hom(factors[:2], factors[2:])
    tensor = TensorMap(target, jnp.zeros((0,), dtype=dtype))

    direct = tensortrace(
        tensor,
        axes=((1,), (3,)),
        output=((0,), (2,)),
        conjugate=True,
    )
    monkeypatch.setattr(
        contractions,
        "sector_spec",
        lambda _space: U1Irrep,
    )
    generic = tensortrace(
        tensor,
        axes=((1,), (3,)),
        output=((0,), (2,)),
        conjugate=True,
    )

    assert direct.storage.data.dtype == generic.storage.data.dtype == dtype
    assert direct.storage.data.shape == generic.storage.data.shape == (6,)
    assert jnp.array_equal(direct.storage.data, generic.storage.data)


@pytest.mark.parametrize(
    "dtype",
    [jnp.bool_, jnp.int8, jnp.int16, jnp.uint8],
    ids=["bool", "int8", "int16", "uint8"],
)
def test_trivial_multiple_trace_matches_generic_small_integer_dtype(
    dtype,
    monkeypatch,
):
    factor = ComplexSpace(2)
    target = hom((factor, factor), (factor, factor))
    values = jnp.asarray(
        [
            1,
            0,
            0,
            1,
            0,
            1,
            1,
            0,
            1,
            1,
            0,
            0,
            0,
            0,
            1,
            1,
        ],
        dtype=dtype,
    )
    if dtype == jnp.int8:
        values = values * jnp.asarray(120, dtype=dtype)
    elif dtype == jnp.int16:
        values = values * jnp.asarray(30_000, dtype=dtype)
    elif dtype == jnp.uint8:
        values = values * jnp.asarray(250, dtype=dtype)
    tensor = TensorMap(target, values)
    arguments = {
        "axes": ((0, 1), (2, 3)),
        "output": ((), ()),
    }

    direct = tensortrace(tensor, **arguments)
    monkeypatch.setattr(
        contractions,
        "sector_spec",
        lambda _space: U1Irrep,
    )
    generic = tensortrace(tensor, **arguments)

    assert direct.storage.data.dtype == generic.storage.data.dtype == dtype
    assert jnp.array_equal(direct.storage.data, generic.storage.data)


def test_trivial_tensortrace_empty_trace_rank_zero_reuses_permute_identity():
    target = hom((), (), sector_type=Trivial)
    tensor = from_dense(target, jnp.asarray(3.0, dtype=jnp.float32))

    result = tensortrace(tensor, axes=((), ()), output=((), ()))

    assert result is tensor


def test_trivial_tensortrace_jit_vmap_and_grad_match_dense_oracle():
    traced = ComplexSpace(3)
    target = hom((ComplexSpace(2), traced), (ComplexSpace(4), traced))
    dense = jnp.arange(72, dtype=jnp.float32).reshape(2, 3, 4, 3)

    @jax.jit
    def run(value):
        result = tensortrace(
            TensorMap(target, value.reshape(-1)),
            axes=((1,), (3,)),
            output=((0,), (2,)),
        )
        return result.storage.data

    expected = jnp.trace(dense, axis1=1, axis2=3).reshape(-1)
    batch = jnp.stack((dense, dense + 1))

    assert jnp.array_equal(run(dense), expected)
    assert jnp.array_equal(
        jax.vmap(run)(batch),
        jnp.stack((expected, jnp.trace(dense + 1, axis1=1, axis2=3).reshape(-1))),
    )
    assert jnp.array_equal(
        jax.grad(lambda value: jnp.sum(run(value) ** 2))(dense),
        jax.grad(
            lambda value: jnp.sum(jnp.trace(value, axis1=1, axis2=3) ** 2)
        )(dense),
    )


def test_trivial_tensortrace_validation_matches_nontrivial_path():
    trivial = from_dense(
        hom((ComplexSpace(2),), (ComplexSpace(3),)),
        jnp.zeros((2, 3), dtype=jnp.float32),
    )
    u1 = space(U1Irrep, {0: 2})
    nontrivial = TensorMap(
        hom((u1,), (u1,)),
        jnp.zeros((4,), dtype=jnp.float32),
    )
    operations = (
        lambda tensor: tensortrace(
            tensor,
            axes=((0, 0), (1, 1)),
            output=((), ()),
        ),
        lambda tensor: tensortrace(
            tensor,
            axes=((0,), (1,)),
            output=((), ()),
            conjugate=0,  # pyright: ignore[reportArgumentType]
        ),
    )

    for operation in operations:
        errors = []
        for tensor in (trivial, nontrivial):
            with pytest.raises((TypeError, ValueError)) as error:
                operation(tensor)
            errors.append((type(error.value), str(error.value)))
        assert errors[0] == errors[1]


def test_trivial_tensortrace_rejects_nondual_pair_before_fast_path(monkeypatch):
    target = hom((ComplexSpace(2),), (ComplexSpace(3),))
    tensor = from_dense(target, jnp.zeros((2, 3), dtype=jnp.float32))

    def explode(*_args, **_kwargs):
        raise AssertionError("invalid trace must not enter numerical execution")

    monkeypatch.setattr(
        contractions,
        "_trivial_tensortrace_validated",
        explode,
    )

    with pytest.raises(ValueError, match="paired trace axes must be dual-compatible"):
        tensortrace(tensor, axes=((0,), (1,)), output=((), ()))


def test_trivial_tensortrace_execution_bypasses_transformer_metadata(monkeypatch):
    traced = ComplexSpace(3)
    target = hom((ComplexSpace(2), traced), (ComplexSpace(4), traced))
    dense = jnp.arange(72, dtype=jnp.float32).reshape(2, 3, 4, 3)
    tensor = from_dense(target, dense)

    def explode(*_args, **_kwargs):
        raise AssertionError("Trivial trace execution must not request metadata")

    monkeypatch.setattr(contractions, "_treepermuter", explode)
    monkeypatch.setattr(contractions._native, "trace_transformer", explode)
    monkeypatch.setattr(contractions, "get_sectorstructure", explode)
    monkeypatch.setattr(contractions, "get_degeneracystructure", explode)
    monkeypatch.setattr(TensorMap, "adjoint", explode)

    result = tensortrace(
        tensor,
        axes=((1,), (3,)),
        output=((0,), (2,)),
        conjugate=True,
    )

    expected = jnp.conj(jnp.trace(dense, axis1=1, axis2=3))
    assert jnp.array_equal(to_dense(result), expected)


def test_trivial_validated_tensortrace_jaxpr_has_no_generic_packing_primitives():
    traced = ComplexSpace(3)
    target = hom((ComplexSpace(2), traced), (ComplexSpace(4), traced))
    destination = hom((ComplexSpace(2),), (ComplexSpace(4),))
    data = jnp.arange(72, dtype=jnp.float32)

    primitives = {
        equation.primitive.name
        for equation in jax.make_jaxpr(
            lambda value: contractions._trivial_tensortrace_validated(
                TensorMap(target, value),
                destination,
                ((0, 1), (2, 3)),
                1,
                1,
                False,
            ).storage.data,
        )(data).jaxpr.eqns
    }

    assert not primitives & {"broadcast_in_dim", "mul", "slice", "scatter-add"}

@pytest.mark.parametrize(
    ("family", "sectors"),
    [
        (Trivial, {(): 2}),
        (Z2Irrep, {0: 1, 1: 1}),
        (Z3Irrep, {0: 1, 1: 1}),
        (Z4Irrep, {0: 1, 1: 1}),
        (U1Irrep, {-1: 1, 0: 1, 1: 1}),
        (SU2Irrep, {0: 1, 1: 1}),
        (U1SU2Irrep, {(0, 0): 1, (0, 1): 1}),
        (FermionParity, {0: 1, 1: 1}),
    ],
)
@pytest.mark.parametrize("order", [(1, 2, 3), (3, 2, 1)])
def test_consumer_layout_matches_original_tree_and_all_input_gradients(
    monkeypatch, family, sectors, order,
):
    import tensor0.operations.contractions.index_notation as notation

    factor = space(family, sectors)
    labels = ((-1, 1, 2), (1, -2, 3), (2, 3, -3))
    seen = set()
    tensors = []
    for group in labels:
        legs = []
        for label in group:
            legs.append(factor.dual() if label > 0 and label in seen else factor)
            seen.add(label)
        tensors.append(_tensor(hom(tuple(legs), ()), jnp.complex64))

    output = ((-3, -1), (-2,))
    original = notation._contract_values
    targets = []
    intermediates = []
    use_targets = True

    def recording(left, right, target=None):
        if target is not None:
            targets.append(target)
        value = original(left, right, target if use_targets else None)
        intermediates.append(value)
        return value

    monkeypatch.setattr(notation, "_contract_values", recording)

    def run(*data):
        values = tuple(TensorMap(tensor.space, item) for tensor, item in zip(tensors, data))
        return ncon(values, labels, order=order, output=output).storage.data

    inputs = tuple(tensor.storage.data for tensor in tensors)
    optimized = jax.jit(run)(*inputs)
    expected_target = family not in (Trivial, FermionParity)
    assert bool(targets) == expected_target
    if expected_target:
        assert targets[-1] == output
    use_targets = False
    intermediates.clear()
    # A changed closure is not part of the JIT cache key.
    reference = jax.jit(lambda *data: run(*data))(*inputs)
    assert intermediates
    assert_allclose(optimized, reference)
    if expected_target:
        intermediates.clear()
        run(*inputs)
        reference_map, reference_labels = intermediates[0].tensor, intermediates[0].labels
        use_targets = True
        intermediates.clear()
        run(*inputs)
        planned_map, planned_labels = intermediates[0].tensor, intermediates[0].labels
        positions = {
            label: axis for axis, label in enumerate(planned_labels[0] + planned_labels[1])
        }
        mapped = permute(planned_map, (
            tuple(positions[label] for label in reference_labels[0]),
            tuple(positions[label] for label in reference_labels[1]),
        ))
        assert mapped.space == reference_map.space
        assert_allclose(mapped.storage.data, reference_map.storage.data)
    else:
        use_targets = True

    def objective(*data):
        return jnp.real(jnp.sum(run(*data)))

    use_targets = False
    original_gradients = jax.jit(jax.grad(objective, argnums=(0, 1, 2)))(*inputs)
    use_targets = True
    planned_gradients = jax.jit(jax.grad(objective, argnums=(0, 1, 2)))(*inputs)
    for actual, expected in zip(planned_gradients, original_gradients):
        assert_allclose(actual, expected)


@pytest.mark.parametrize(
    ("family", "sectors"),
    [
        (SU2Irrep, {0: 1, 1: 1}),
        (U1SU2Irrep, {(0, 0): 1, (0, 1): 1}),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.complex64, jnp.complex128])
@jax.enable_x64()
def test_nonabelian_consecutive_consumer_layouts_match_unplanned_tree_and_ad(
    monkeypatch, family, sectors, dtype,
):
    import tensor0.operations.contractions.index_notation as notation

    factor = space(family, sectors)
    labels = ((-1, 1, 2), (1, -2, 3), (2, 4, -3), (3, 4, -4))
    seen = set()
    tensors = []
    for group in labels:
        legs = tuple(
            factor.dual() if label > 0 and label in seen else factor
            for label in group
        )
        seen.update(label for label in group if label > 0)
        tensors.append(_tensor(hom(legs, ()), dtype))

    original = notation._contract_values
    use_targets = False
    stages = []

    def recording(left, right, target=None):
        result = original(left, right, target if use_targets else None)
        stages.append(result)
        return result

    monkeypatch.setattr(notation, "_contract_values", recording)
    inputs = tuple(tensor.storage.data for tensor in tensors)

    def run(*data):
        values = tuple(
            TensorMap(tensor.space, item)
            for tensor, item in zip(tensors, data, strict=True)
        )
        return ncon(values, labels, order=(1, 2, 3, 4),
                    output=((-4, -1), (-3, -2))).storage.data

    reference = jax.jit(run)(*inputs)
    stages.clear()
    run(*inputs)
    baseline_stages = tuple(stages)
    assert len(baseline_stages) == 3
    stages.clear()
    use_targets = True
    planned = jax.jit(lambda *data: run(*data))(*inputs)
    assert len(stages) == 3
    stages.clear()
    run(*inputs)
    planned_stages = tuple(stages)
    assert_allclose(planned, reference)
    if dtype == jnp.complex128:
        dense_inputs = [np.asarray(to_dense(tensor)) for tensor in tensors]

        def dense_oracle(leaf_count, output_labels):
            arguments = []
            for dense, group in zip(dense_inputs[:leaf_count], labels[:leaf_count], strict=True):
                arguments.extend((dense, [label + 10 for label in group]))
            arguments.append([label + 10 for label in output_labels])
            return np.einsum(*arguments, optimize=False)

        oracle = dense_oracle(4, (-4, -1, -3, -2))
        output_space = hom((factor, factor), (factor.dual(), factor.dual()))
        for data in (reference, planned):
            np.testing.assert_allclose(
                to_dense(TensorMap(output_space, data)), oracle,
                rtol=1e-12, atol=1e-12,
            )

    for leaf_count, (baseline_node, planned_node) in enumerate(zip(
        baseline_stages[:2], planned_stages[:2], strict=True,
    ), start=2):
        baseline_map, baseline_labels = baseline_node.tensor, baseline_node.labels
        planned_map, planned_labels = planned_node.tensor, planned_node.labels
        assert planned_labels != baseline_labels
        positions = {
            label: axis
            for axis, label in enumerate(planned_labels[0] + planned_labels[1])
        }
        mapped = permute(planned_map, (
            tuple(positions[label] for label in baseline_labels[0]),
            tuple(positions[label] for label in baseline_labels[1]),
        ))
        assert mapped.space == baseline_map.space
        actual = np.asarray(mapped.storage.data)
        expected = np.asarray(baseline_map.storage.data)
        # Two producer contractions and a two-term unitary recoupling can
        # cancel components. Use a small normwise roundoff budget for this
        # short chain, not a componentwise relative tolerance at zero.
        scale = max(np.linalg.norm(actual, ord=np.inf), np.linalg.norm(expected, ord=np.inf))
        budget = 8 * np.finfo(actual.real.dtype).eps * scale
        assert np.linalg.norm(actual - expected, ord=np.inf) <= budget
        if dtype == jnp.complex128:
            oracle = dense_oracle(leaf_count, baseline_labels[0] + baseline_labels[1])
            for tensor in (baseline_map, mapped):
                np.testing.assert_allclose(to_dense(tensor), oracle, rtol=1e-12, atol=1e-12)

    def objective(*data):
        return jnp.real(jnp.sum(run(*data)))

    use_targets = False
    baseline_grads = jax.jit(jax.grad(objective, argnums=(0, 1, 2, 3)))(*inputs)
    use_targets = True
    planned_grads = jax.jit(jax.grad(objective, argnums=(0, 1, 2, 3)))(*inputs)
    for actual, expected in zip(planned_grads, baseline_grads, strict=True):
        assert_allclose(actual, expected)


@pytest.mark.parametrize("order", [(1, 2, 3, 4), (4, 3, 2, 1), (2, 4, 1, 3)])
def test_u1_intermediate_layout_four_node_tree_matches_dense_and_ad(order):
    factor = space(U1Irrep, {-1: 1, 0: 2, 1: 1})
    labels = ((-1, 1, 2), (1, -2, 3), (2, 4, -3), (3, 4, -4))
    seen = set()
    tensors = []
    for group in labels:
        legs = []
        for label in group:
            legs.append(factor.dual() if label > 0 and label in seen else factor)
            seen.add(label)
        tensors.append(_tensor(hom(tuple(legs), ()), jnp.complex64))

    output = ((-4, -1), (-3, -2))

    def run(data):
        first = TensorMap(tensors[0].space, data)
        return ncon((first, *tensors[1:]), labels, order=order, output=output)

    result = jax.jit(run)(tensors[0].storage.data)
    assert result.space == hom(
        (factor, factor), (factor.dual(), factor.dual()),
    )
    # All legs are represented in codomain at the leaves; the output's domain
    # has the dual orientation of its corresponding visible dense indices.
    dense_inputs = [np.asarray(to_dense(tensor)) for tensor in tensors]

    def dense_oracle(first):
        return np.einsum(
            first, [0, 4, 5], dense_inputs[1], [4, 1, 6],
            dense_inputs[2], [5, 7, 2], dense_inputs[3], [6, 7, 3],
            [3, 0, 2, 1], optimize=True,
        )

    assert_allclose(to_dense(result), dense_oracle(dense_inputs[0]))
    tangent = jnp.ones_like(tensors[0].storage.data)
    value, derivative = jax.jit(jax.jvp, static_argnums=0)(
        lambda data: run(data).storage.data,
        (tensors[0].storage.data,), (tangent,),
    )
    assert_allclose(value, result.storage.data)
    tangent_dense = to_dense(TensorMap(tensors[0].space, tangent))
    assert_allclose(
        to_dense(TensorMap(result.space, derivative)),
        dense_oracle(np.asarray(tangent_dense)),
    )
    gradient = jax.jit(jax.grad(lambda data: jnp.real(jnp.sum(to_dense(run(data))))))(
        tensors[0].storage.data,
    )
    # A complex JAX gradient of real(sum(dense linear_map(data))) contains the
    # unconjugated coefficient of each packed input basis vector.
    expected_gradient = []
    for axis in range(tensors[0].storage.data.size):
        basis = np.zeros(tensors[0].storage.data.shape, dtype=np.complex64)
        basis[axis] = 1
        dense_basis = to_dense(TensorMap(tensors[0].space, jnp.asarray(basis)))
        expected_gradient.append(np.sum(dense_oracle(np.asarray(dense_basis))))
    assert_allclose(gradient, np.asarray(expected_gradient))
