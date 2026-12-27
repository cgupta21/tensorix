"""Integration test: linear regression trained via manual gradient descent."""

from __future__ import annotations

import pytest

import tensorix as tx


@pytest.mark.integration
def test_linear_regression_manual_gradient_descent() -> None:
    rng = tx.create_generator(2026)
    n = 64
    x = tx.randn(n, 1, dtype=tx.FLOAT64, generator=rng)
    true_w = 2.5
    true_b = -0.7
    y = x * true_w + true_b

    w = tx.tensor([[0.0]], dtype=tx.FLOAT64, requires_grad=True)
    b = tx.tensor(0.0, dtype=tx.FLOAT64, requires_grad=True)
    lr = 0.2

    initial_loss: float | None = None
    final_loss = 0.0
    for _ in range(80):
        pred = x @ w + b
        diff = pred - y
        loss = (diff * diff).mean()
        if initial_loss is None:
            initial_loss = float(loss.item())
        final_loss = float(loss.item())

        w.zero_grad()
        b.zero_grad()
        loss.backward()

        assert w.grad is not None and b.grad is not None
        with tx.no_grad():
            w = tx.tensor(
                (w - lr * w.grad).numpy(), dtype=tx.FLOAT64, requires_grad=True
            )
            b = tx.tensor(
                (b - lr * b.grad).numpy(), dtype=tx.FLOAT64, requires_grad=True
            )

    assert initial_loss is not None
    assert final_loss < initial_loss * 1e-6
    assert w.item() == pytest.approx(true_w, abs=1e-3)
    assert b.item() == pytest.approx(true_b, abs=1e-3)
