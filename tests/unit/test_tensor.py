"""Unit tests for the Tensor class, storage semantics, and NumPy interop."""

from __future__ import annotations

import numpy as np
import pytest

import tensorix as tx
from tensorix.exceptions import DeviceError, DTypeError, ShapeError


@pytest.mark.unit
def test_tensor_construction_scalars_and_sequences() -> None:
    s_bool = tx.Tensor(True)
    assert s_bool.shape == ()
    assert s_bool.ndim == 0
    assert s_bool.size == 1
    assert s_bool.dtype == tx.BOOL
    assert s_bool.item() is True

    s_int = tx.Tensor(7)
    assert s_int.shape == ()
    assert s_int.dtype == tx.INT64
    assert s_int.item() == 7

    s_float = tx.Tensor(3.5)
    assert s_float.shape == ()
    assert s_float.dtype == tx.FLOAT32
    assert s_float.item() == pytest.approx(3.5)

    vec = tx.Tensor([1, 2, 3])
    assert vec.shape == (3,)
    assert vec.ndim == 1
    assert vec.size == 3
    assert vec.dtype == tx.INT64
    assert vec.device == "cpu"
    assert vec.strides == (8,)

    mat = tx.Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert mat.shape == (2, 2)
    assert mat.dtype == tx.FLOAT32
    assert mat.tolist() == [[1.0, 2.0], [3.0, 4.0]]

    empty = tx.Tensor([])
    assert empty.shape == (0,)
    assert empty.size == 0
    assert empty.dtype == tx.FLOAT32


@pytest.mark.unit
def test_tensor_construction_validation() -> None:
    with pytest.raises(DeviceError):
        tx.Tensor([1.0], device="cuda")
    with pytest.raises(DTypeError):
        tx.Tensor(np.array([1.0], dtype=np.float16))
    with pytest.raises(DTypeError):
        tx.Tensor([1.0], dtype="complex64")
    with pytest.raises(ShapeError):
        tx.Tensor([[1, 2], [3]])


@pytest.mark.unit
def test_tensor_copy_and_mutation_isolation() -> None:
    raw = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    t = tx.Tensor(raw)  # copy=True by default
    raw[0] = 999.0
    assert t.tolist() == [1.0, 2.0, 3.0]

    exported = t.numpy()  # copy=True by default
    exported[1] = -5.0
    assert t.tolist() == [1.0, 2.0, 3.0]

    ro_view = t.numpy(copy=False)
    assert ro_view.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        ro_view[0] = 42.0

    cloned = t.clone()
    assert cloned.tolist() == t.tolist()
    assert cloned is not t

    same = t.astype(tx.FLOAT32, copy=False)
    assert same is t
    converted = t.astype(tx.FLOAT64)
    assert converted.dtype == tx.FLOAT64


@pytest.mark.unit
def test_tensor_numpy_array_protocol_and_priority() -> None:
    t = tx.Tensor([1.0, 2.0, 3.0], dtype=tx.FLOAT32)
    assert t.__array_priority__ == 1000

    arr_copy = np.asarray(t)
    arr_copy[0] = 100.0
    assert t.tolist() == [1.0, 2.0, 3.0]

    arr_cast = np.array(t, dtype=np.float64)
    assert arr_cast.dtype == np.float64

    with pytest.raises(ValueError, match="zero-copy"):
        t.__array__(dtype=np.float64, copy=False)

    ro = t.__array__(copy=False)
    assert ro.flags.writeable is False

    # Binary op with NumPy array on the left returns a Tensor via __radd__.
    lhs = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    res = lhs + t
    assert isinstance(res, tx.Tensor)
    np.testing.assert_allclose(res.numpy(), [11.0, 22.0, 33.0])


@pytest.mark.unit
def test_tensor_container_and_repr_protocols() -> None:
    scalar = tx.Tensor(5)
    with pytest.raises(ShapeError):
        len(scalar)
    with pytest.raises(ShapeError):
        list(scalar)
    assert bool(scalar) is True
    assert bool(tx.Tensor(0)) is False

    vec = tx.Tensor([1, 2, 3])
    assert len(vec) == 3
    assert [item.item() for item in vec] == [1, 2, 3]
    with pytest.raises(ShapeError):
        vec.item()
    with pytest.raises(ShapeError):
        bool(vec)

    text = repr(tx.Tensor([1, 2]))
    assert text.startswith("Tensor(")
    assert "dtype=int64" in text
    assert str(tx.Tensor([1, 2])) == text


@pytest.mark.unit
def test_tensor_from_tensor_dtype_conversion() -> None:
    a = tx.Tensor([1, 2, 3], dtype=tx.INT32)
    b = tx.Tensor(a, dtype=tx.FLOAT64)
    assert b.dtype == tx.FLOAT64
    assert b.tolist() == [1.0, 2.0, 3.0]
