"""Exercise registered CUDA partition callbacks without requiring a GPU."""

import jax
from jax.interpreters import mlir
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from jaxlib.mlir import ir
import numpy as np
import pytest

from tensor0._stride import _jax


F32 = np.dtype("float32")


def test_dot_partition_preserves_cuda_and_reduces_storage_axis(monkeypatch):
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]), ("batch",))
    storage = NamedSharding(mesh, PartitionSpec("batch", None))
    batch = NamedSharding(mesh, PartitionSpec("batch"))
    operand = jax.ShapeDtypeStruct((2, 4), F32, sharding=storage)
    result = jax.ShapeDtypeStruct((2,), F32, sharding=batch)
    args = ((), False, F32, "cuda", mesh, (operand, operand), result)
    callbacks = _jax._partitioned_dot
    assert callbacks.partition is not None and callbacks.infer_sharding_from_operands is not None
    _, function, output, inputs = callbacks.partition(*args)
    assert output == callbacks.infer_sharding_from_operands(*args) == batch
    assert inputs == (storage, storage)
    monkeypatch.setattr(_jax, "execute_dot", lambda *a, **kw: kw["platform"])
    assert function(np.zeros(operand.shape, F32), np.zeros(operand.shape, F32)) == "cuda"


@pytest.mark.parametrize("operation,static", [
    ("copy", ((), 4, F32)),
    ("accumulation", ((), 4, F32, (), False)),
    ("reduction", ((), (), (), 4, F32, ())),
    ("update", ((),)),
])
def test_partition_callbacks_preserve_platform(monkeypatch, operation, static):
    callbacks = getattr(_jax, f"_partitioned_{operation}")
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]), ("batch",))
    sharding = NamedSharding(mesh, PartitionSpec("batch", None))
    result = jax.ShapeDtypeStruct((2, 4), F32, sharding=sharding)
    args = (*static, "cuda", mesh)
    shapes = (result,)
    if operation == "update":
        # Update follows the base, even if the source is replicated.
        source = jax.ShapeDtypeStruct((2, 4), F32, sharding=NamedSharding(mesh, PartitionSpec()))
        scalar = jax.ShapeDtypeStruct((), F32)
        shapes = (source, result, scalar, scalar)
        with mlir.make_ir_context(), ir.Location.unknown():
            types = [ir.RankedTensorType.get(s.shape, ir.F32Type.get()) for s in shapes]
            assert callbacks.sharding_rule(*args, types, types[1:2]) == (
                "batch0 source, batch0 result, ,  -> batch0 result")

    _, function, output_sharding, _ = callbacks.partition(*args, shapes, result)
    assert output_sharding == sharding
    assert callbacks.infer_sharding_from_operands(*args, shapes, result) == sharding
    assert callbacks.propagate_user_sharding(*args, result) == sharding
    observed = []
    monkeypatch.setattr(_jax, f"execute_{operation}", lambda *a, **kw: observed.append(kw["platform"]))
    function(*(np.zeros(s.shape, F32) for s in shapes))
    assert observed == ["cuda"]
