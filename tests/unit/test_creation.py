"""Unit tests for tensor creation and deterministic random factories."""

from __future__ import annotations

import numpy as np
import pytest

import tensorix as tx
from tensorix.exceptions import ConfigurationError, DeviceError, DTypeError, ShapeError


@pytest.mark.unit
def test_zeros_ones_empty_full_and_like_factories() -> None:
    z = tx.zeros(2, 3)
    assert z.shape == (2, 3)
    assert z.dtype == tx.FLOAT32
    np.testing.assert_array_equal(z.numpy(), np.zeros((2, 3), dtype=np.float32))

    o = tx.ones((2, 3), dtype=tx.FLOAT64)
    assert o.shape == (2, 3)
    assert o.dtype == tx.FLOAT64
    np.testing.assert_array_equal(o.numpy(), np.ones((2, 3), dtype=np.float64))

    e = tx.empty(3, 4)
    assert e.shape == (3, 4)
    assert e.dtype == tx.FLOAT32

    f_int = tx.full((2, 2), 5)
    assert f_int.dtype == tx.INT64
    np.testing.assert_array_equal(f_int.numpy(), np.full((2, 2), 5, dtype=np.int64))

    f_bool = tx.full(3, True)
    assert f_bool.dtype == tx.BOOL
    assert f_bool.tolist() == [True, True, True]

    f_float = tx.full((1, 2), 2.5)
    assert f_float.dtype == tx.FLOAT32
    np.testing.assert_allclose(f_float.numpy(), [[2.5, 2.5]])

    assert tx.zeros_like(f_int).dtype == tx.INT64
    assert tx.zeros_like(f_int).shape == (2, 2)
    assert tx.ones_like(f_float).dtype == tx.FLOAT32
    np.testing.assert_allclose(tx.ones_like(f_float).numpy(), [[1.0, 1.0]])
    fl = tx.full_like(f_int, 9, dtype=tx.INT32)
    assert fl.dtype == tx.INT32
    assert fl.tolist() == [[9, 9], [9, 9]]


@pytest.mark.unit
def test_eye_arange_linspace() -> None:
    id3 = tx.eye(3)
    np.testing.assert_array_equal(id3.numpy(), np.eye(3, dtype=np.float32))

    rect = tx.eye(2, 4, k=1, dtype=tx.INT32)
    np.testing.assert_array_equal(rect.numpy(), np.eye(2, 4, k=1, dtype=np.int32))

    ar_int = tx.arange(5)
    assert ar_int.dtype == tx.INT64
    assert ar_int.tolist() == [0, 1, 2, 3, 4]

    ar_flt = tx.arange(0.0, 1.0, 0.25)
    assert ar_flt.dtype == tx.FLOAT32
    np.testing.assert_allclose(ar_flt.numpy(), [0.0, 0.25, 0.5, 0.75])

    ls = tx.linspace(0.0, 1.0, 5)
    assert ls.dtype == tx.FLOAT32
    np.testing.assert_allclose(ls.numpy(), [0.0, 0.25, 0.5, 0.75, 1.0])


@pytest.mark.unit
def test_deterministic_random_factories() -> None:
    with tx.seed_context(123):
        a_rand = tx.rand(3, 4)
        a_randn = tx.randn(3, 4, dtype=tx.FLOAT64)
        a_int = tx.randint(0, 10, (2, 5))

    with tx.seed_context(123):
        b_rand = tx.rand((3, 4))
        b_randn = tx.randn((3, 4), dtype=tx.FLOAT64)
        b_int = tx.randint(0, 10, (2, 5))

    np.testing.assert_array_equal(a_rand.numpy(), b_rand.numpy())
    np.testing.assert_array_equal(a_randn.numpy(), b_randn.numpy())
    np.testing.assert_array_equal(a_int.numpy(), b_int.numpy())
    assert a_rand.dtype == tx.FLOAT32
    assert a_randn.dtype == tx.FLOAT64
    assert a_int.dtype == tx.INT64
    assert bool((a_rand >= 0.0).min().item()) is True
    assert bool((a_rand < 1.0).min().item()) is True

    # Isolated generator override
    g1 = tx.create_generator(99)
    g2 = tx.create_generator(99)
    np.testing.assert_array_equal(
        tx.randn(4, generator=g1).numpy(),
        tx.randn(4, generator=g2).numpy(),
    )

    # Single-arg randint(high)
    r_single = tx.randint(5, shape=(4,), generator=tx.create_generator(1))
    assert r_single.shape == (4,)


@pytest.mark.unit
def test_creation_validation_errors() -> None:
    with pytest.raises(ShapeError):
        tx.zeros(-1, 2)
    with pytest.raises(ShapeError):
        tx.ones(True, 2)  # type: ignore[arg-type]
    with pytest.raises(DeviceError):
        tx.zeros(2, device="mps")
    with pytest.raises(ConfigurationError):
        tx.arange(0, 5, 0)
    with pytest.raises(ShapeError):
        tx.linspace(0, 1, -3)
    with pytest.raises(DTypeError):
        tx.rand(2, dtype=tx.INT32)
    with pytest.raises(DTypeError):
        tx.randn(2, dtype=tx.INT64)
    with pytest.raises(DTypeError):
        tx.randint(0, 5, (2,), dtype=tx.FLOAT32)
    with pytest.raises(ConfigurationError):
        tx.randint(5, 5, (2,))
    with pytest.raises(ConfigurationError):
        tx.randint(True, 5, (2,))  # type: ignore[arg-type]
