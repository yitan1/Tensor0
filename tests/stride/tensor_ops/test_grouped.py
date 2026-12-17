"""Grouped transform records, packing and conversion contracts."""

from math import prod
from types import SimpleNamespace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensor0 import SU2Irrep, _native, hom, space
from tensor0._stride import _tensor_ops as _transform
from tensor0.operations.transforms import _treepermuter
from tensor0.structure import get_degeneracystructure

from tests.stride.support.availability import check_cuda_rejection, native_available
from tests.stride.support.oracles.grouped import oracle


pytestmark = pytest.mark.skipif(not native_available(), reason='native CPU stride is unavailable')


def block(shape, strides, offset):
    return SimpleNamespace(sizes=shape, strides=strides, offset=offset)


@pytest.fixture
def singlet_swap():
    spin = space(SU2Irrep, {1: 1})
    target = hom((spin, spin), ())
    layout = get_degeneracystructure(target)
    groups = _treepermuter(target, target, (1, 0), ()).generic_data
    return layout, layout, jnp.float32, (1, 0), groups


def test_native_scalar_binds_in_source_dtype(singlet_swap, monkeypatch):
    coefficients = []
    bind = _transform.accumulation_p.bind

    def capture(data, *factors, **kwargs):
        if data is source:  # Exclude JAX's internal rebind with tracers.
            coefficients.extend(factors)
        return bind(data, *factors, **kwargs)

    monkeypatch.setattr(_transform.accumulation_p, 'bind', capture)
    source = jnp.array([3.0], dtype=jnp.float32)
    result = _transform._strided_grouped_transform(source, *singlet_swap)
    factor, = coefficients
    assert isinstance(factor, np.ndarray) and factor.shape == () and factor.dtype == source.dtype
    np.testing.assert_array_equal(result, -source)


def test_native_scalar_preserves_strict_mixed_dtype_rejection(singlet_swap):
    source = jnp.ones(1, dtype=jnp.float16)
    with jax.numpy_dtype_promotion('strict'), pytest.raises(jax.dtypes.TypePromotionError):
        _transform._strided_grouped_transform(source, *singlet_swap)


def test_dynamic_scalar_matrix_remains_differentiable(singlet_swap):
    layout, _, dtype, permutation, _ = singlet_swap

    def run(source, matrix):
        group = SimpleNamespace(src_indices=(0,), dst_indices=(0,), transform=matrix)
        groups = cast(tuple[_native.GenericTransformData, ...], (group,))
        return _transform._strided_grouped_transform(source, layout, layout, dtype, permutation, groups).sum()

    source = jnp.array([3.0], dtype=jnp.float32)
    matrix = jnp.ones((1, 1), dtype=source.dtype)
    gradient = jax.jit(jax.grad(run, argnums=1))(source, matrix)
    np.testing.assert_array_equal(gradient, [[3.0]])


def test_direct_conversion_follows_multiplication():
    with jax.enable_x64():
        layout = SimpleNamespace(subblockstructure=(block((1,), (1,), 0),), total_dim=1)
        groups = (SimpleNamespace(src_indices=(0,), dst_indices=(0,), transform=np.asarray([[1.5]])),)
        for src, dst, expected in ((jnp.int32, jnp.float64, 25165825.5),
                                   (jnp.int32, jnp.float32, 25165824),
                                   (jnp.float64, jnp.float32, 25165826)):
            source = jnp.asarray([16777217], dtype=src)
            convert = lambda: _transform._strided_grouped_transform(source, layout, layout, dst, (0,), groups)
            if not check_cuda_rejection(source, convert, result_dtype=dst):
                np.testing.assert_array_equal(convert(), [expected])
        source = jnp.ones(1, dtype=jnp.float16)
        run = lambda values: _transform._strided_grouped_transform(values, layout, layout, jnp.float32, (0,), groups)
        if check_cuda_rejection(source, lambda: run(source), result_dtype=jnp.float32):
            return
        primal, tangent = jax.jvp(run, (source,), (source,))
        assert primal.dtype == tangent.dtype == jnp.float32
        np.testing.assert_array_equal(tangent, [1.5])
        gradient = jax.vjp(run, source)[1](jnp.ones(1, dtype=jnp.float32))[0]
        assert gradient.dtype == source.dtype
        np.testing.assert_array_equal(gradient, [1.5])


@pytest.mark.parametrize('factor', [0, 1])
def test_scalar_matrix_coefficient_short_circuit(factor):
    layout = SimpleNamespace(subblockstructure=(block((), (), 0),), total_dim=1)
    groups = (SimpleNamespace(src_indices=(0,), dst_indices=(0,), transform=np.asarray([[factor]])),)
    source = jnp.asarray([jnp.nan])
    result = _transform._strided_grouped_transform(source, layout, layout, source.dtype, (), groups)
    if factor == 0:
        assert result[0] == 0
    else:
        assert np.isnan(result[0])


def fixture_layouts(complex_matrix=False):
    sources = (block((2, 3), (3, -1), 2), block((2, 3), (0, 1), 3), block((2, 3), (3, 1), 0), block((0, 3), (3, 1), 6))
    destinations = tuple((block((3, 2), (6, 3), offset) for offset in range(3))) + (block((3, 0), (6, 3), 18),)
    matrix = np.asarray([[1, 2, -1], [-1, 0.5, 2]], dtype=np.complex64 if complex_matrix else np.float32)
    if complex_matrix:
        matrix[0, 1] += 1j
    groups = (SimpleNamespace(src_indices=(0, 1, 0), dst_indices=(2, 0), transform=matrix), SimpleNamespace(src_indices=(2,), dst_indices=(1,), transform=np.asarray([[-2]])), SimpleNamespace(src_indices=(3,), dst_indices=(3,), transform=np.asarray([[3]])))
    return (SimpleNamespace(subblockstructure=sources, total_dim=6), SimpleNamespace(subblockstructure=destinations, total_dim=18), groups)


@pytest.mark.parametrize('dtype', [jnp.float16, jnp.bfloat16, jnp.float32, jnp.complex64])
@pytest.mark.parametrize('batch_shape', [(), (2,), (2, 0)])
def test_direct_only_repeated_reads_ad_and_no_pack(dtype, batch_shape):
    source_layout, destination_layout, groups = fixture_layouts()
    groups = tuple((SimpleNamespace(src_indices=(source_index,), dst_indices=(destination_index,), transform=np.asarray([[factor]])) for source_index, destination_index, factor in ((1, 0, 1), (1, 1, -2), (0, 2, 0)))) + groups[2:]
    source = jnp.arange(prod(batch_shape) * 6, dtype=jnp.float32).astype(dtype).reshape((*batch_shape, 6))
    arguments = (source_layout, destination_layout, source.dtype, (1, 0), groups)
    run = lambda values: _transform._strided_grouped_transform(values, *arguments)
    expected = lambda values: oracle(values, *arguments)
    if check_cuda_rejection(source, lambda: run(source)):
        return
    lowered = jax.jit(run).lower(source)
    text = lowered.as_text()
    assert text.count('stablehlo.custom_call') == 1
    assert 'stride_accumulation_' in text
    for name in ('stride_copy_', 'stride_update_', 'stablehlo.dot_general', 'stablehlo.gather', 'stablehlo.scatter'):
        assert name not in text
    np.testing.assert_array_equal(lowered.compile()(source), expected(source))
    tangent = jnp.ones_like(source)
    np.testing.assert_array_equal(jax.jvp(run, (source,), (tangent,))[1], jax.jvp(expected, (source,), (tangent,))[1])
    cotangent = jnp.ones((*batch_shape, 18), dtype=dtype)
    np.testing.assert_array_equal(jax.vjp(run, source)[1](cotangent)[0], jax.vjp(expected, source)[1](cotangent)[0])


@pytest.mark.parametrize('src_dtype,dst_dtype', [
    (jnp.float16, jnp.float32), (jnp.float32, jnp.complex64),
    (jnp.complex64, jnp.float32), (jnp.complex64, jnp.complex64),
])
def test_interleaved_matrix_buckets_preserve_order_batches_and_ad(src_dtype, dst_dtype):
    blocks = tuple(block((2,), (1,), 2 * i) for i in range(8)) + (
        block((1,), (1,), 16), block((1,), (1,), 17),
    )
    layout = SimpleNamespace(subblockstructure=blocks, total_dim=18)
    weight = 1j if dst_dtype == jnp.complex64 else 2
    groups = tuple(SimpleNamespace(src_indices=src, dst_indices=dst, transform=np.asarray(matrix))
                   for src, dst, matrix in (
                       ((0, 1), (6, 7), [[1, weight], [-1, 0]]),
                       ((2, 3), (2,), [[-1, 2]]),
                       ((4,), (5,), [[-2]]),
                       ((8, 9), (9, 8), [[2, 1], [1, 0]]),
                       ((5, 6), (0, 4), [[0, -1], [weight, 1]]),
                       ((7,), (3, 1), [[2], [-1]]),
                   ))
    args = (layout, layout, dst_dtype, (0,), cast(tuple[_native.GenericTransformData, ...], groups))
    run = lambda x: _transform._strided_grouped_transform(x, *args)
    reference = lambda x: oracle(x, *args)
    source = jnp.arange(54, dtype=jnp.float32).reshape(3, 18).astype(src_dtype)
    if src_dtype == jnp.complex64:
        source += 1j * source[:, ::-1]
    if check_cuda_rejection(source, lambda: run(source), result_dtype=dst_dtype):
        return
    lowered = jax.jit(run).lower(source)
    # Two nonadjacent 2x2 matrices share a dot; the width-one 2x2 stays separate.
    assert lowered.as_text().count('stablehlo.dot_general') == 4
    expected = reference(source)
    np.testing.assert_array_equal(lowered.compile()(source), expected)
    np.testing.assert_array_equal(jax.jit(jax.vmap(run))(source), expected)
    tangent = source[:, ::-1]
    np.testing.assert_array_equal(jax.jvp(run, (source,), (tangent,))[1], reference(tangent))
    cotangent = expected[:, ::-1]
    graph = jax.make_jaxpr(lambda x, ct: jax.vjp(run, x)[1](ct))(source, cotangent)
    # Both matrix pack and unpack pullbacks have a single data operand.
    maps = [eqn for eqn in graph.jaxpr.eqns if eqn.primitive is _transform.accumulation_p
            and len(eqn.params['records']) > 1]
    assert len(maps) == 2 and all(len(eqn.invars) == 1 for eqn in maps)
    np.testing.assert_array_equal(jax.vjp(run, source)[1](cotangent)[0],
                                  jax.vjp(reference, source)[1](cotangent)[0])


def test_multi_tree_pack_conversion_is_unchanged():
    with jax.enable_x64():
        source_layout = SimpleNamespace(subblockstructure=(block((1,), (1,), 0),), total_dim=1)
        destination_layout = SimpleNamespace(subblockstructure=(block((1,), (1,), 0), block((1,), (1,), 1)), total_dim=2)
        groups = (SimpleNamespace(src_indices=(0,), dst_indices=(0, 1), transform=np.asarray([[1.5], [2.5]])),)
        run = jax.jit(lambda source: _transform._strided_grouped_transform(source, source_layout, destination_layout, jnp.float32, (0,), groups))
        source = jnp.asarray([16777217], dtype=jnp.float64)
        if check_cuda_rejection(source, lambda: run(source), result_dtype=jnp.float32, op="copy"):
            return
        np.testing.assert_array_equal(run(source), [25165824, 41943040])
        text = run.lower(source).as_text()
        assert text.count('stablehlo.custom_call') == 2
        assert 'stride_accumulation_' not in text
        assert 'stride_update_' not in text


@pytest.mark.parametrize('batch_shape', [(), (2,), (0,), (2, 0)])
def test_no_groups(batch_shape):
    layout = SimpleNamespace(subblockstructure=(), total_dim=0)
    source = jnp.zeros((*batch_shape, 0))
    run = lambda values: _transform._strided_grouped_transform(values, layout, layout, values.dtype, (), ())
    result = jax.jit(run)(source)
    assert result.shape == source.shape
    np.testing.assert_array_equal(jax.vjp(run, source)[1](result)[0], source)


def test_pack_unpack_records_and_shapes(monkeypatch):
    source_layout, destination_layout, groups = fixture_layouts()
    calls = []
    direct_calls = []
    update_calls = []

    def capture(source, **parameters):
        calls.append((source.dtype, parameters))
        return jnp.zeros((*source.shape[:-1], parameters['output_size']), dtype=parameters['dtype'])
    monkeypatch.setattr(_transform.copy_p, 'bind', capture)

    def capture_direct(source, *coefficients, **parameters):
        direct_calls.append((source.dtype, coefficients, parameters))
        return jnp.zeros((*source.shape[:-1], parameters['output_size']), dtype=parameters['dtype'])

    def capture_update(source, base, alpha, beta, **parameters):
        update_calls.append((source, base, alpha, beta, parameters))
        return base
    monkeypatch.setattr(_transform.accumulation_p, 'bind', capture_direct)
    monkeypatch.setattr(_transform.update_p, 'bind', capture_update)
    _transform._strided_grouped_transform(jnp.arange(6, dtype=jnp.float16), source_layout, destination_layout, jnp.float32, (1, 0), groups)
    assert len(calls) == len(direct_calls) == len(update_calls) == 1
    assert calls[0][0] == direct_calls[0][0] == jnp.float16
    assert calls[0][1]['dtype'] == jnp.float32
    assert tuple((record.destination_offset for record in calls[0][1]['records'])) == (0, 6, 12)
    assert tuple((record.source_offset for record in update_calls[0][-1]['records'])) == (0, 6)
    assert update_calls[0][0].shape == (12,)
    assert update_calls[0][1].shape == (18,)
    records = (*direct_calls[0][-1]['records'], *update_calls[0][-1]['records'])
    destinations = [record.destination_offset + sum((index * stride for index, stride in zip(coordinate, record.destination_strides))) for record in records for coordinate in np.ndindex(record.logical_shape)]
    assert sorted(destinations) == list(range(18))
    assert all((not hasattr(record, 'scale') for record in records))


@pytest.mark.parametrize('side', ['source', 'destination'])
def test_group_shape_errors(side):
    source_layout, destination_layout, groups = fixture_layouts()
    layout = source_layout if side == 'source' else destination_layout
    subblocks = list(layout.subblockstructure)
    index = 1 if side == 'source' else 0
    original = subblocks[index]
    subblocks[index] = block((1, 6), original.strides, original.offset)
    layout.subblockstructure = tuple(subblocks)
    with pytest.raises(ValueError, match=f'generic tree transform {side} subblock shapes are inconsistent'):
        _transform._strided_grouped_transform(jnp.arange(6, dtype=jnp.float32), source_layout, destination_layout, jnp.float32, (1, 0), groups)


def test_native_pack_address_validation():
    source_layout, destination_layout, groups = fixture_layouts()
    with pytest.raises(Exception, match='(?i)(bounds|storage)'):
        _transform._strided_grouped_transform(jnp.ones(5), source_layout, destination_layout, jnp.float32, (1, 0), groups).block_until_ready()
