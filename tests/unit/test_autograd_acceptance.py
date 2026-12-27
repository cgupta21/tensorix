"""Targeted Phase 04 acceptance checks for Phase 03 autograd."""

from __future__ import annotations

import numpy as np
import pytest

import tensorix as tx


@pytest.mark.unit
def test_pos_and_multi_axis_reductions_gradcheck() -> None:
    rng = tx.create_generator(101)
    x = tx.randn(2, 3, 4, dtype=tx.FLOAT64, generator=rng)

    assert tx.gradcheck(lambda t: (+t).sum(), [x])
    assert tx.gradcheck(lambda t: t.sum(axis=(0, 2)).sum(), [x])
    assert tx.gradcheck(lambda t: t.mean(axis=(0, 2), keepdims=True).sum(), [x])
    assert tx.gradcheck(lambda t: t.std(axis=1, ddof=1).sum(), [x])


@pytest.mark.unit
def test_batched_broadcast_matmul_and_nd_dot_gradcheck() -> None:
    rng = tx.create_generator(102)
    a = tx.randn(2, 1, 3, 4, dtype=tx.FLOAT64, generator=rng)
    b = tx.randn(1, 2, 4, 2, dtype=tx.FLOAT64, generator=rng)
    assert tx.gradcheck(lambda x, y: (x @ y).sum(), [a, b])

    m = tx.randn(3, 4, dtype=tx.FLOAT64, generator=rng)
    v4 = tx.randn(4, dtype=tx.FLOAT64, generator=rng)
    v3 = tx.randn(3, dtype=tx.FLOAT64, generator=rng)
    assert tx.gradcheck(lambda x, y: x.dot(y).sum(), [m, v4])
    assert tx.gradcheck(lambda x, y: x.dot(y).sum(), [v3, m])

    # General N-D dot (3-D @ 3-D)
    t1 = tx.randn(2, 2, 3, dtype=tx.FLOAT64, generator=rng)
    t2 = tx.randn(2, 3, 2, dtype=tx.FLOAT64, generator=rng)
    assert tx.gradcheck(lambda x, y: x.dot(y).sum(), [t1, t2])


@pytest.mark.unit
def test_min_tie_breaking_and_shared_branch_retain_graph() -> None:
    x = tx.tensor([4.0, 1.0, 1.0, 3.0], dtype=tx.FLOAT64, requires_grad=True)
    x.min().backward()
    assert x.grad is not None
    np.testing.assert_allclose(x.grad.numpy(), [0.0, 0.5, 0.5, 0.0])

    # Shared branch with retain_graph=True accumulated twice
    a = tx.tensor(2.0, dtype=tx.FLOAT64, requires_grad=True)
    branch = a * a
    loss = branch * 3.0 + branch * 5.0  # 8 * a^2 => d/da = 16a = 32
    loss.backward(retain_graph=True)
    assert a.grad is not None
    assert a.grad.item() == pytest.approx(32.0)
    loss.backward(retain_graph=False)
    assert a.grad.item() == pytest.approx(64.0)


@pytest.mark.unit
def test_mutable_external_index_array_cannot_corrupt_backward() -> None:
    x = tx.tensor([10.0, 20.0, 30.0, 40.0], dtype=tx.FLOAT64, requires_grad=True)
    idx_np = np.array([1, 1, 3], dtype=np.int64)
    y = x[idx_np].sum()

    # Mutate external index array AFTER forward, BEFORE backward.
    idx_np[:] = 0
    y.backward()
    assert x.grad is not None
    np.testing.assert_allclose(x.grad.numpy(), [0.0, 2.0, 0.0, 1.0])


@pytest.mark.unit
def test_mutable_exported_view_and_tuple_index_safety() -> None:
    x = tx.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=tx.FLOAT64, requires_grad=True)
    row_idx = np.array([0, 0], dtype=np.int64)
    col_idx = np.array([1, 1], dtype=np.int64)
    y = x[(row_idx, col_idx)].sum()

    row_idx[:] = 1
    col_idx[:] = 0
    y.backward()
    assert x.grad is not None
    np.testing.assert_allclose(x.grad.numpy(), [[0.0, 2.0], [0.0, 0.0]])
