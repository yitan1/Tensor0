"""Independent affine read/write proofs under AD and batching."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensor0 import SU2Irrep, hom, space
from tensor0.structure import get_degeneracystructure
from tensor0._stride._jax import accumulation_p
from tensor0._stride._layout import AffineRecord
from tensor0._stride._tensor_ops import (
    _strided_affine_transform,
    _strided_grouped_transform,
    _strided_tree_transform,
)
from tests.stride.support.availability import native_available


RECORDS = tuple(AffineRecord((4,), (1,), 0, (2,), offset) for offset in (0, 1))


def independent(source, factor):
    return accumulation_p.bind(source, factor, records=RECORDS,
        coefficient_records=(0,), output_size=8, dtype=np.dtype('float32'),
        outputs_disjoint=True)


def reference(source, factor):
    return jnp.stack((source * factor, source), axis=-1).reshape(8)


def accumulation_equations(function, *arguments):
    return [equation for equation in jax.make_jaxpr(function)(*arguments).jaxpr.eqns
            if equation.primitive is accumulation_p]


def hints(equation):
    return tuple(equation.params.get(key, False) for key in ('sources_disjoint', 'outputs_disjoint'))


@pytest.mark.parametrize('kind', ['abelian', 'generic'])
def test_tree_producer_proofs_follow_selections(kind):
    factor_space = space(SU2Irrep, {0: 2, 1: 3})
    layout = get_degeneracystructure(hom((factor_space, factor_space),
                                       (factor_space, factor_space)))
    blocks = layout.subblockstructure
    first, second = next((i, j) for i in range(len(blocks))
                         for j in range(i + 1, len(blocks))
                         if tuple(blocks[i].sizes) == tuple(blocks[j].sizes))
    source = jnp.ones(layout.total_dim, dtype=jnp.float32)

    for sources, destinations, expected in (
        ((first, second), (first, second), (True, True)),
        ((first, first), (first, second), (False, True)),
        ((first, second), (first, first), (True, False)),
    ):
        transformer = SimpleNamespace(kind=kind)
        selections = tuple(zip(sources, destinations, strict=True))
        if kind == 'abelian':
            transformer.abelian_data = tuple(SimpleNamespace(src=src, dst=dst, coeff=np.float32(2))
                                             for src, dst in selections)
        else:
            transformer.generic_data = tuple(SimpleNamespace(
                src_indices=(src,), dst_indices=(dst,), transform=np.array([[2]], dtype=np.float32))
                for src, dst in selections)
        equations = accumulation_equations(
            lambda data: _strided_tree_transform(
                data, source_layout=layout, destination_layout=layout,
                result_dtype=data.dtype, permutation=(), transformer=transformer), source)
        assert len(equations) == 1
        assert hints(equations[0]) == expected


def test_raw_source_proof_defaults_to_false():
    source, factor = jnp.arange(4, dtype=jnp.float32), jnp.float32(1.25)
    forward = accumulation_equations(
        lambda data, tangent: jax.jvp(lambda value: independent(value, factor),
                                     (data,), (tangent,)), source, source)
    assert len(forward) == 2
    assert all(hints(equation) == (False, True) for equation in forward)
    coefficient_forward = accumulation_equations(
        lambda coefficient: jax.jvp(lambda alpha: independent(source, alpha),
                                   (coefficient,), (jnp.float32(.5),)), factor)
    assert len(coefficient_forward) == 2
    assert all(hints(equation) == (False, True) for equation in coefficient_forward)
    reverse = accumulation_equations(
        lambda cotangent: jax.vjp(lambda value: independent(value, factor), source)[1](cotangent),
        jnp.ones(8, dtype=jnp.float32))
    reverse = [equation for equation in reverse if equation.params['output_size'] == 4]
    assert reverse
    assert all(hints(equation) == (True, False) for equation in reverse)
    batched = accumulation_equations(jax.vmap(independent), jnp.stack((source, source)),
                                    jnp.asarray([0., 2.], dtype=jnp.float32))
    assert len(batched) == 1 and hints(batched[0]) == (False, True)


def affine(source, factor, sources, destinations, **proof):
    blocks = tuple(SimpleNamespace(sizes=(4,), strides=(2,), offset=i) for i in range(2))
    return _strided_affine_transform(
        source, source_subblocks=blocks, destination_subblocks=blocks,
        entries=zip(sources, destinations, (factor, np.float32(-2)), strict=True),
        permutation=(), output_size=8, result_dtype=source.dtype,
        shape_error='unexpected shape', **proof,
    )


def test_arbitrary_subblock_inputs_default_to_no_source_proof():
    source = jnp.arange(8, dtype=jnp.float32)
    factor = jnp.float32(2)
    equations = accumulation_equations(lambda data: affine(data, factor, (0, 1), (0, 1)), source)
    assert len(equations) == 1 and hints(equations[0]) == (False, True)

    # Distinct indices in a duck-typed layout need not imply distinct addresses.
    block = SimpleNamespace(sizes=(4,), strides=(1,), offset=0)
    source_layout = SimpleNamespace(subblockstructure=(block, block))
    destination_layout = SimpleNamespace(subblockstructure=(
        block, SimpleNamespace(sizes=(4,), strides=(1,), offset=4)), total_dim=8)
    groups = tuple(SimpleNamespace(src_indices=(i,), dst_indices=(i,), transform=np.array([[i + 1]]))
                   for i in range(2))
    equations = accumulation_equations(lambda data: _strided_grouped_transform(
        data, source_layout, destination_layout, data.dtype, (0,), groups), source)
    assert len(equations) == 1 and hints(equations[0]) == (False, True)


@pytest.mark.parametrize('sources,destinations,expected', [
    ((0, 1), (1, 0), (True, True)),
    ((0, 0), (1, 0), (False, True)),
    ((0, 1), (1, 1), (True, False)),
])
def test_affine_proofs_survive_jvp_and_batch_and_swap_on_transpose(sources, destinations, expected):
    source, factor = jnp.arange(8, dtype=jnp.float32), jnp.float32(1.25)
    operation = lambda data, alpha: affine(data, alpha, sources, destinations, source_subblocks_partitioned=True)
    forward = accumulation_equations(lambda data, alpha: jax.jvp(
        operation, (data, alpha), (jnp.ones_like(data), jnp.float32(.5))), source, factor)
    assert len(forward) == 3 and all(hints(equation) == expected for equation in forward)
    batched = accumulation_equations(jax.vmap(operation), jnp.stack((source, source)),
                                    jnp.asarray([0., 2.], dtype=jnp.float32))
    assert len(batched) == 1 and hints(batched[0]) == expected
    reverse = lambda ct: jax.linear_transpose(lambda data: operation(data, factor), source)(ct)[0]
    reverse_equations = accumulation_equations(reverse, source)
    assert len(reverse_equations) == 1 and hints(reverse_equations[0]) == expected[::-1]
    twice = accumulation_equations(jax.linear_transpose(reverse, source), source)
    assert len(twice) == 1 and hints(twice[0]) == expected

    if native_available():
        def oracle(data, alpha):
            result = jnp.zeros_like(data)
            for src, dst, weight in zip(sources, destinations, (alpha, -2), strict=True):
                result = result.at[dst::2].add(data[src::2] * weight)
            return result

        cotangent = jnp.arange(8, dtype=jnp.float32) - 3
        np.testing.assert_allclose(jax.jit(operation)(source, factor), oracle(source, factor))
        np.testing.assert_allclose(jax.jit(reverse)(cotangent),
                                   jax.vjp(lambda data: oracle(data, factor), source)[1](cotangent)[0])
        for function, arguments, output_hint in ((operation, (source, factor), expected[1]),
                                                 (reverse, (cotangent,), expected[0])):
            text = jax.jit(function).lower(*arguments).as_text()
            assert f'outputs_disjoint = {int(output_hint)}' in text
            assert 'sources_disjoint' not in text


@pytest.mark.skipif(not native_available(), reason='native CPU stride unavailable')
def test_disjoint_forward_reverse_coefficients_and_second_order():
    source = jnp.asarray([1., -2., 3., .25], dtype=jnp.float32)
    cotangent = jnp.arange(8, dtype=jnp.float32) / 8
    compiled = jax.jit(independent)
    for factor in (0., 1., -1.25):
        factor = jnp.float32(factor)
        np.testing.assert_array_equal(compiled(source, factor), reference(source, factor))
        actual = jax.jit(lambda data, coefficient: (
            jax.jvp(independent, (data, coefficient), (jnp.ones_like(data), jnp.float32(.5))),
            jax.vjp(independent, data, coefficient)[1](cotangent)))(source, factor)
        expected = (jax.jvp(reference, (source, factor), (jnp.ones_like(source), jnp.float32(.5))),
                    jax.vjp(reference, source, factor)[1](cotangent))
        for value, wanted in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_allclose(value, wanted, rtol=2e-6, atol=2e-6)
    hessian = lambda operation: jax.jacfwd(jax.grad(
        lambda coefficient: jnp.sum(operation(source, coefficient) ** 2)))
    np.testing.assert_allclose(jax.jit(hessian(independent))(jnp.float32(0)),
                               hessian(reference)(jnp.float32(0)), rtol=2e-6, atol=2e-6)
    text = compiled.lower(source, jnp.float32(2)).as_text()
    assert 'outputs_disjoint = 1' in text
    generic = jax.jit(lambda value: accumulation_p.bind(value, records=(RECORDS[0],) * 2,
        output_size=8, dtype=value.dtype))
    np.testing.assert_array_equal(generic(source), reference(source, jnp.float32(2)).at[1::2].set(0))
    assert 'outputs_disjoint = 0' in generic.lower(source).as_text()
