"""Unit and property tests for tensor operations, shapes, indexing, and edge cases."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

import tensorix as tx
from tensorix.exceptions import ShapeError


@pytest.mark.unit
def test_arithmetic_and_reflected_scalar_ops() -> None:
    a = tx.tensor([1, 2, 3], dtype=tx.INT32)
    b = tx.tensor([4, 5, 6], dtype=tx.INT32)

    assert (a + b).tolist() == [5, 7, 9]
    assert (10 + a).tolist() == [11, 12, 13]
    assert (10 - a).tolist() == [9, 8, 7]
    assert (a * 2).tolist() == [2, 4, 6]
    assert (2 * a).tolist() == [2, 4, 6]
    assert (b // a).tolist() == [4, 2, 2]
    assert (10 // a).tolist() == [10, 5, 3]
    assert (b % a).tolist() == [0, 1, 0]
    assert (10 % a).tolist() == [0, 0, 1]
    assert (a**2).tolist() == [1, 4, 9]
    assert (2**a).tolist() == [2, 4, 8]
    assert (-a).tolist() == [-1, -2, -3]
    assert (+a).tolist() == [1, 2, 3]
    assert abs(-a).tolist() == [1, 2, 3]

    # True division promotes integers to floating-point.
    div = a / b
    assert div.dtype == tx.FLOAT32
    np.testing.assert_allclose(div.numpy(), [0.25, 0.4, 0.5])
    # Python int scalar defaults to int64; int32 + int64 -> int64 -> float64.
    rdiv = 6 / a
    assert rdiv.dtype == tx.FLOAT64
    np.testing.assert_allclose(rdiv.numpy(), [6.0, 3.0, 2.0])


@pytest.mark.unit
def test_matmul_and_dot_across_ranks() -> None:
    v1 = tx.tensor([1.0, 2.0, 3.0])
    v2 = tx.tensor([4.0, 5.0, 6.0])
    assert (v1 @ v2).shape == ()
    assert (v1 @ v2).item() == pytest.approx(32.0)
    assert v1.dot(v2).item() == pytest.approx(32.0)

    # 2-D @ 2-D
    m1 = tx.tensor([[1.0, 2.0], [3.0, 4.0]])
    m2 = tx.tensor([[5.0, 6.0], [7.0, 8.0]])
    np.testing.assert_allclose((m1 @ m2).numpy(), m1.numpy() @ m2.numpy())
    np.testing.assert_allclose(m1.matmul(m2).numpy(), m1.numpy() @ m2.numpy())

    # Batched 3-D @ 2-D
    batch = tx.randn(4, 2, 3, generator=tx.create_generator(1))
    weight = tx.randn(3, 5, generator=tx.create_generator(2))
    out = batch @ weight
    assert out.shape == (4, 2, 5)
    np.testing.assert_allclose(out.numpy(), batch.numpy() @ weight.numpy(), rtol=1e-5)

    # Reflected matmul with NumPy array
    lhs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    rm = lhs @ m1
    assert isinstance(rm, tx.Tensor)
    np.testing.assert_allclose(rm.numpy(), m1.numpy())

    # 0-D dot works, 0-D matmul raises ShapeError
    assert tx.dot(tx.tensor(2.0), tx.tensor(3.0)).item() == pytest.approx(6.0)
    with pytest.raises(ShapeError):
        tx.matmul(tx.tensor(2.0), tx.tensor(3.0))
    with pytest.raises(ShapeError):
        tx.matmul(m1, tx.ones(3, 2))


@pytest.mark.unit
def test_comparisons_return_bool_tensors() -> None:
    a = tx.tensor([1, 2, 3])
    b = tx.tensor([2, 2, 2])
    assert (a == b).dtype == tx.BOOL
    assert (a == b).tolist() == [False, True, False]
    assert (a != b).tolist() == [True, False, True]
    assert (a < b).tolist() == [True, False, False]
    assert (a <= b).tolist() == [True, True, False]
    assert (a > b).tolist() == [False, False, True]
    assert (a >= b).tolist() == [False, True, True]


@pytest.mark.unit
def test_unary_math_ops_and_float_promotion() -> None:
    x_int = tx.tensor([0, 1, 4], dtype=tx.INT32)
    assert x_int.exp().dtype == tx.FLOAT32
    np.testing.assert_allclose(x_int.exp().numpy(), np.exp([0, 1, 4]), rtol=1e-6)
    np.testing.assert_allclose(x_int.sqrt().numpy(), np.sqrt([0, 1, 4]), rtol=1e-6)

    x_i64 = tx.tensor([1, 2], dtype=tx.INT64)
    assert x_i64.log().dtype == tx.FLOAT64
    np.testing.assert_allclose(x_i64.log().numpy(), np.log([1, 2]), rtol=1e-12)

    x = tx.tensor([0.0, 0.5, 1.0], dtype=tx.FLOAT64)
    np.testing.assert_allclose(x.sin().numpy(), np.sin(x.numpy()), rtol=1e-12)
    np.testing.assert_allclose(x.cos().numpy(), np.cos(x.numpy()), rtol=1e-12)
    np.testing.assert_allclose(x.tanh().numpy(), np.tanh(x.numpy()), rtol=1e-12)


@pytest.mark.unit
def test_reductions_axis_keepdims_and_empty_behavior() -> None:
    x = tx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=tx.FLOAT64)
    np_x = x.numpy()

    assert x.sum().item() == pytest.approx(21.0)
    np.testing.assert_allclose(x.sum(axis=0).numpy(), np.sum(np_x, axis=0))
    assert x.sum(axis=1, keepdims=True).shape == (2, 1)
    assert x.mean().item() == pytest.approx(3.5)
    np.testing.assert_allclose(x.min(axis=-1).numpy(), np.min(np_x, axis=-1))
    np.testing.assert_allclose(
        x.max(axis=0, keepdims=True).numpy(), np.max(np_x, axis=0, keepdims=True)
    )
    np.testing.assert_allclose(
        x.var(axis=1, ddof=1).numpy(), np.var(np_x, axis=1, ddof=1)
    )
    np.testing.assert_allclose(x.std(axis=0).numpy(), np.std(np_x, axis=0))

    assert x.argmin().dtype == tx.INT64
    assert x.argmin().item() == 0
    assert x.argmax(axis=1).tolist() == [2, 2]
    assert x.argmax(axis=1, keepdims=True).shape == (2, 1)

    # Empty tensors
    empty = tx.zeros(0, 3)
    assert empty.sum().item() == pytest.approx(0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert np.isnan(empty.mean().item())
        assert len(caught) >= 1  # warnings are NOT silently swallowed
    with pytest.raises(ShapeError):
        empty.min()
    with pytest.raises(ShapeError):
        empty.max()
    with pytest.raises(ShapeError):
        empty.argmin()
    with pytest.raises(ShapeError):
        empty.argmax()
    with pytest.raises(ShapeError):
        x.sum(axis=5)
    with pytest.raises(ShapeError):
        x.sum(axis=(0, 0))


@pytest.mark.unit
def test_shape_manipulation_combine_and_split() -> None:
    x = tx.arange(6).reshape(2, 3)
    assert x.shape == (2, 3)
    assert x.flatten().tolist() == [0, 1, 2, 3, 4, 5]
    assert x.T.shape == (3, 2)
    assert x.transpose().shape == (3, 2)
    assert x.transpose(1, 0).shape == (3, 2)
    assert x.permute(1, 0).shape == (3, 2)

    u = x.unsqueeze(0)
    assert u.shape == (1, 2, 3)
    assert u.squeeze(0).shape == (2, 3)
    assert u.squeeze().shape == (2, 3)

    a = tx.ones(2, 2, dtype=tx.INT32)
    b = tx.zeros(2, 2, dtype=tx.FLOAT32)
    cat = tx.concatenate([a, b], axis=0)
    assert cat.shape == (4, 2)
    assert cat.dtype == tx.FLOAT32

    st_t = tx.stack([a, b], axis=0)
    assert st_t.shape == (2, 2, 2)
    assert st_t.dtype == tx.FLOAT32

    parts = tx.split(cat, 2, axis=0)
    assert len(parts) == 2
    assert parts[0].shape == (2, 2)
    assert parts[1].shape == (2, 2)

    with pytest.raises(ShapeError):
        x.reshape(4, 4)
    with pytest.raises(ShapeError):
        x.squeeze(0)
    with pytest.raises(ShapeError):
        tx.concatenate([])
    with pytest.raises(ShapeError):
        tx.stack([])
    with pytest.raises(ShapeError):
        tx.split(cat, 3, axis=0)


@pytest.mark.unit
def test_indexing_modes() -> None:
    x = tx.arange(12).reshape(3, 4)
    assert x[0, 1].item() == 1
    assert x[-1, -1].item() == 11
    assert x[1:, ::2].tolist() == [[4, 6], [8, 10]]

    # Boolean mask indexing with Tensor
    mask = x > 7
    assert x[mask].tolist() == [8, 9, 10, 11]

    # Advanced integer indexing
    idx = tx.tensor([0, 2])
    assert x[idx].shape == (2, 4)
    assert x[idx, tx.tensor([1, 3])].tolist() == [1, 11]

    with pytest.raises(ShapeError):
        _ = x[10]


@pytest.mark.unit
def test_numerical_edge_cases_emit_warnings_and_ieee_values() -> None:
    zero = tx.tensor([0.0], dtype=tx.FLOAT64)
    neg = tx.tensor([-1.0], dtype=tx.FLOAT64)
    big = tx.tensor([1000.0], dtype=tx.FLOAT64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        div_inf = tx.tensor([1.0], dtype=tx.FLOAT64) / zero
        log_neg = neg.log()
        sqrt_neg = neg.sqrt()
        exp_ovf = big.exp()

    assert np.isposinf(div_inf.item())
    assert np.isnan(log_neg.item())
    assert np.isnan(sqrt_neg.item())
    assert np.isposinf(exp_ovf.item())
    assert len(caught) >= 4


@pytest.mark.unit
@settings(max_examples=50, deadline=None)
@given(pair=hnp.mutually_broadcastable_shapes(num_shapes=2, max_dims=4, max_side=5))
def test_hypothesis_broadcasting_parity_with_numpy(
    pair: hnp.BroadcastableShapes,
) -> None:
    shape_a, shape_b = pair.input_shapes
    rng = np.random.default_rng(0)
    np_a = rng.standard_normal(shape_a, dtype=np.float32)
    np_b = rng.standard_normal(shape_b, dtype=np.float32)

    ta = tx.Tensor(np_a)
    tb = tx.Tensor(np_b)

    np.testing.assert_allclose((ta + tb).numpy(), np_a + np_b, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose((ta * tb).numpy(), np_a * np_b, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal((ta > tb).numpy(), np_a > np_b)


@pytest.mark.unit
@settings(max_examples=40, deadline=None)
@given(
    shape=st.lists(st.integers(min_value=1, max_value=4), min_size=1, max_size=4).map(
        tuple
    )
)
def test_hypothesis_shape_and_reduction_parity(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(1)
    np_x = rng.standard_normal(shape, dtype=np.float64)
    tx_x = tx.Tensor(np_x)

    np.testing.assert_allclose(tx_x.sum().item(), np.sum(np_x), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        tx_x.mean().item(), np.mean(np_x), rtol=1e-12, atol=1e-12
    )
    assert tx_x.flatten().shape == (np_x.size,)
