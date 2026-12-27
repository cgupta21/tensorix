"""Comprehensive unit, gradcheck, and lifecycle tests for TENSORIX autograd."""

from __future__ import annotations

import threading
import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis.extra import numpy as hnp

import tensorix as tx
from tensorix.exceptions import AutogradError, DTypeError, ShapeError


@pytest.mark.unit
def test_chain_rule_branching_and_shared_operands() -> None:
    # f(x) = x*x + x => f'(x) = 2x + 1
    x = tx.tensor(3.0, dtype=tx.FLOAT64, requires_grad=True)
    y = x * x + x
    assert x.is_leaf is True
    assert y.is_leaf is False
    assert y.grad_fn is not None
    y.backward()
    assert x.grad is not None
    assert x.grad.item() == pytest.approx(7.0)
    # Non-leaf does not retain .grad
    assert y.grad is None

    # Branching graph
    a = tx.tensor(2.0, dtype=tx.FLOAT64, requires_grad=True)
    b = tx.tensor(-3.0, dtype=tx.FLOAT64, requires_grad=True)
    c = a * b
    d = c + a * a
    loss = d * 2.0
    loss.backward()
    assert a.grad is not None and b.grad is not None
    assert a.grad.item() == pytest.approx(2.0 * (-3.0 + 4.0))
    assert b.grad.item() == pytest.approx(2.0 * 2.0)


@pytest.mark.unit
def test_gradient_accumulation_zero_grad_and_retain_graph() -> None:
    x = tx.tensor([1.0, 2.0, 3.0], dtype=tx.FLOAT64, requires_grad=True)
    y = (x * x).sum()

    y.backward(retain_graph=True)
    assert x.grad is not None
    np.testing.assert_allclose(x.grad.numpy(), [2.0, 4.0, 6.0])

    # Second backward accumulates without zero_grad
    y.backward(retain_graph=False)
    np.testing.assert_allclose(x.grad.numpy(), [4.0, 8.0, 12.0])

    # Graph is now released; calling backward again raises AutogradError
    with pytest.raises(AutogradError, match="released"):
        y.backward()

    x.zero_grad()
    assert x.grad is None


@pytest.mark.unit
def test_gradcheck_arithmetic_and_unary_math() -> None:
    a = tx.tensor([0.5, 1.2, 2.0], dtype=tx.FLOAT64)
    b = tx.tensor([1.5, 0.8, 1.1], dtype=tx.FLOAT64)

    assert tx.gradcheck(lambda x, y: (x + y).sum(), [a, b])
    assert tx.gradcheck(lambda x, y: (x - y).sum(), [a, b])
    assert tx.gradcheck(lambda x, y: (x * y).sum(), [a, b])
    assert tx.gradcheck(lambda x, y: (x / y).sum(), [a, b])
    assert tx.gradcheck(lambda x, y: (x**y).sum(), [a, b])
    assert tx.gradcheck(lambda x: (-x).sum(), [a])
    assert tx.gradcheck(lambda x: abs(x).sum(), [tx.tensor([-1.5, 0.7, 2.3])])
    assert tx.gradcheck(lambda x: x.exp().sum(), [a])
    assert tx.gradcheck(lambda x: x.log().sum(), [a])
    assert tx.gradcheck(lambda x: x.sqrt().sum(), [a])
    assert tx.gradcheck(lambda x: x.sin().sum(), [a])
    assert tx.gradcheck(lambda x: x.cos().sum(), [a])
    assert tx.gradcheck(lambda x: x.tanh().sum(), [a])


@pytest.mark.unit
def test_abs_subgradient_convention_at_zero() -> None:
    x = tx.tensor([-2.0, 0.0, 3.0], dtype=tx.FLOAT64, requires_grad=True)
    abs(x).sum().backward()
    assert x.grad is not None
    np.testing.assert_array_equal(x.grad.numpy(), [-1.0, 0.0, 1.0])


@pytest.mark.unit
def test_gradcheck_matmul_and_dot_across_ranks() -> None:
    rng = tx.create_generator(7)
    v1 = tx.randn(4, dtype=tx.FLOAT64, generator=rng)
    v2 = tx.randn(4, dtype=tx.FLOAT64, generator=rng)
    m1 = tx.randn(2, 3, dtype=tx.FLOAT64, generator=rng)
    m2 = tx.randn(3, 4, dtype=tx.FLOAT64, generator=rng)
    b1 = tx.randn(2, 3, 4, dtype=tx.FLOAT64, generator=rng)
    b2 = tx.randn(4, 2, dtype=tx.FLOAT64, generator=rng)

    assert tx.gradcheck(lambda x, y: x @ y, [v1, v2])
    assert tx.gradcheck(lambda x, y: x.dot(y), [v1, v2])
    assert tx.gradcheck(lambda x, y: (x @ y).sum(), [m1, m2])
    assert tx.gradcheck(lambda x, y: (x @ y).sum(), [b1, b2])
    assert tx.gradcheck(lambda x, y: (x @ y).sum(), [v2, b2])
    assert tx.gradcheck(lambda x, y: (x @ y).sum(), [b1, v1])
    assert tx.gradcheck(lambda x, y: x.dot(y), [tx.tensor(2.0), tx.tensor(3.0)])
    assert tx.gradcheck(lambda x, y: (x.dot(y)).sum(), [m1, m2])


@pytest.mark.unit
def test_gradcheck_reductions_and_extrema_tie_breaking() -> None:
    rng = tx.create_generator(11)
    x = tx.randn(2, 3, dtype=tx.FLOAT64, generator=rng)

    assert tx.gradcheck(lambda t: t.sum(), [x])
    assert tx.gradcheck(lambda t: t.sum(axis=1, keepdims=True).sum(), [x])
    assert tx.gradcheck(lambda t: t.mean(axis=0).sum(), [x])
    assert tx.gradcheck(lambda t: t.var(axis=1, ddof=0).sum(), [x])
    assert tx.gradcheck(lambda t: t.var(axis=1, ddof=1).sum(), [x])
    assert tx.gradcheck(lambda t: t.std(axis=1, ddof=0).sum(), [x])

    # Distinct values for smooth extrema check
    distinct = tx.tensor([[1.0, 3.0, 2.0], [6.0, 4.0, 5.0]], dtype=tx.FLOAT64)
    assert tx.gradcheck(lambda t: t.max(axis=1).sum(), [distinct])
    assert tx.gradcheck(lambda t: t.min(axis=0, keepdims=True).sum(), [distinct])

    # Tie-breaking convention: split gradient equally across tied extrema.
    tied = tx.tensor([2.0, 5.0, 5.0, 1.0], dtype=tx.FLOAT64, requires_grad=True)
    tied.max().backward()
    assert tied.grad is not None
    np.testing.assert_allclose(tied.grad.numpy(), [0.0, 0.5, 0.5, 0.0])


@pytest.mark.unit
def test_gradcheck_shape_combine_split_and_dtype_cast() -> None:
    rng = tx.create_generator(13)
    x = tx.randn(2, 3, dtype=tx.FLOAT64, generator=rng)
    y = tx.randn(2, 3, dtype=tx.FLOAT64, generator=rng)

    assert tx.gradcheck(lambda t: t.reshape(3, 2).sum(), [x])
    assert tx.gradcheck(lambda t: t.flatten().sum(), [x])
    assert tx.gradcheck(lambda t: t.unsqueeze(1).squeeze(1).sum(), [x])
    assert tx.gradcheck(lambda t: t.transpose().sum(), [x])
    assert tx.gradcheck(lambda t: t.permute(1, 0).sum(), [x])
    assert tx.gradcheck(lambda a, b: tx.concatenate([a, b], axis=0).sum(), [x, y])
    assert tx.gradcheck(lambda a, b: tx.stack([a, b], axis=1).sum(), [x, y])
    assert tx.gradcheck(lambda t: (tx.split(t, 3, axis=1)[1] * 2.0).sum(), [x])

    # Float dtype cast preserves backward flow back to input dtype.
    xf = tx.tensor([1.0, 2.0, 3.0], dtype=tx.FLOAT32, requires_grad=True)
    xd = xf.astype(tx.FLOAT64)
    assert xd.requires_grad is True
    (xd * 2.0).sum().backward()
    assert xf.grad is not None
    assert xf.grad.dtype == tx.FLOAT32
    np.testing.assert_allclose(xf.grad.numpy(), [2.0, 2.0, 2.0])

    # Casting to integer detaches cleanly.
    xi = xf.astype(tx.INT64)
    assert xi.requires_grad is False
    assert xi.grad_fn is None


@pytest.mark.unit
def test_indexing_backward_and_repeated_indices_accumulate() -> None:
    x = tx.tensor([10.0, 20.0, 30.0, 40.0], dtype=tx.FLOAT64, requires_grad=True)
    idx = tx.tensor([1, 1, 3, 1])
    y = x[idx].sum()
    y.backward()
    assert x.grad is not None
    np.testing.assert_allclose(x.grad.numpy(), [0.0, 3.0, 0.0, 1.0])

    # Boolean mask indexing
    x2 = tx.tensor([1.0, 5.0, 2.0, 6.0], dtype=tx.FLOAT64, requires_grad=True)
    mask = x2 > 3.0
    (x2[mask] * 2.0).sum().backward()
    assert x2.grad is not None
    np.testing.assert_allclose(x2.grad.numpy(), [0.0, 2.0, 0.0, 2.0])

    # Integer & slice indexing
    x3 = tx.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=tx.FLOAT64, requires_grad=True)
    (x3[0, 1] + x3[:, 0].sum()).backward()
    assert x3.grad is not None
    np.testing.assert_allclose(x3.grad.numpy(), [[1.0, 1.0], [1.0, 0.0]])


@pytest.mark.unit
def test_storage_mutation_safety_for_saved_values() -> None:
    src = np.array([2.0, 3.0], dtype=np.float64)
    x = tx.Tensor(src, requires_grad=True)
    w = tx.tensor([5.0, 7.0], dtype=tx.FLOAT64, requires_grad=True)
    y = (x * w).sum()

    # Mutating original external array cannot affect backward.
    src[:] = 999.0
    # Even mutating exported numpy copy cannot affect backward.
    exported = x.numpy()
    exported[:] = -100.0

    y.backward()
    assert x.grad is not None and w.grad is not None
    np.testing.assert_allclose(x.grad.numpy(), [5.0, 7.0])
    np.testing.assert_allclose(w.grad.numpy(), [2.0, 3.0])


@pytest.mark.unit
def test_grad_mode_contexts_nesting_and_thread_isolation() -> None:
    x = tx.tensor([1.0, 2.0], dtype=tx.FLOAT64, requires_grad=True)
    assert tx.is_grad_enabled() is True

    with pytest.raises(RuntimeError, match="boom"), tx.no_grad():
        assert tx.is_grad_enabled() is False
        y = x * 2.0
        assert y.requires_grad is False
        with tx.enable_grad():
            assert tx.is_grad_enabled() is True
            z = x * 3.0
            assert z.requires_grad is True
        assert tx.is_grad_enabled() is False
        raise RuntimeError("boom")
    assert tx.is_grad_enabled() is True

    # Context-local isolation across threads
    seen_in_thread: list[bool] = []

    def worker() -> None:
        seen_in_thread.append(tx.is_grad_enabled())

    with tx.no_grad():
        t = threading.Thread(target=worker)
        t.start()
        t.join()
    assert seen_in_thread == [True]


@pytest.mark.unit
def test_detach_requires_grad_validation_and_invalid_backward() -> None:
    with pytest.raises(DTypeError):
        tx.tensor([1, 2], dtype=tx.INT64, requires_grad=True)

    x = tx.tensor([1.0, 2.0], requires_grad=True)
    y = x * 2.0
    with pytest.raises(AutogradError, match="leaf"):
        y.requires_grad_(False)

    d = y.detach()
    assert d.requires_grad is False
    assert d.is_leaf is True
    assert d.grad_fn is None

    with pytest.raises(AutogradError, match="does not require"):
        d.backward()
    with pytest.raises(AutogradError, match="scalar"):
        y.backward()
    with pytest.raises(DTypeError):
        y.backward(gradient=tx.tensor([1, 1], dtype=tx.INT64))
    with pytest.raises(ShapeError):
        y.backward(gradient=tx.tensor([1.0, 1.0, 1.0]))

    # Disabling requires_grad_ on leaf clears .grad
    y.sum().backward()
    assert x.grad is not None
    x.requires_grad_(False)
    assert x.grad is None


@pytest.mark.unit
def test_deep_graph_traversal_exceeds_recursion_limit() -> None:
    # Build a chain deeper than Python's default recursion limit (1000).
    x = tx.tensor(1.0, dtype=tx.FLOAT64, requires_grad=True)
    y = x
    depth = 1500
    for _ in range(depth):
        y = y + 1.0
    y.backward()
    assert x.grad is not None
    assert x.grad.item() == pytest.approx(1.0)


@pytest.mark.unit
def test_numerical_warnings_preserved_in_backward() -> None:
    x = tx.tensor([0.0], dtype=tx.FLOAT64, requires_grad=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        y = x.log().sum()
        y.backward()
    assert x.grad is not None
    assert np.isposinf(x.grad.item())
    assert len(caught) >= 1


@pytest.mark.unit
@settings(max_examples=30, deadline=None)
@given(pair=hnp.mutually_broadcastable_shapes(num_shapes=2, max_dims=4, max_side=4))
def test_hypothesis_broadcasting_backward_matches_gradcheck(
    pair: hnp.BroadcastableShapes,
) -> None:
    shape_a, shape_b = pair.input_shapes
    rng = np.random.default_rng(42)
    a = tx.Tensor(rng.standard_normal(shape_a, dtype=np.float64), requires_grad=True)
    b = tx.Tensor(rng.standard_normal(shape_b, dtype=np.float64), requires_grad=True)
    out = (a * b + a).sum()
    out.backward()
    assert a.grad is not None and b.grad is not None
    assert a.grad.shape == shape_a
    assert b.grad.shape == shape_b

    expected_a = np.broadcast_to(b.numpy() + 1.0, np.broadcast_shapes(shape_a, shape_b))
    expected_b = np.broadcast_to(a.numpy(), np.broadcast_shapes(shape_a, shape_b))
    from tensorix.autograd.node import unbroadcast

    np.testing.assert_allclose(
        a.grad.numpy(), unbroadcast(expected_a, shape_a), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        b.grad.numpy(), unbroadcast(expected_b, shape_b), rtol=1e-12, atol=1e-12
    )
