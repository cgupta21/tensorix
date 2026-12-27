"""Lightweight Phase 03 autograd examples (no nn or optim modules)."""

from __future__ import annotations

import tensorix as tx


def example_scalar_ad() -> None:
    x = tx.tensor(3.0, dtype=tx.FLOAT64, requires_grad=True)
    y = x * x + 2.0 * x + 1.0
    y.backward()
    print(
        f"[scalar AD] x=3.0, y={y.item()}, "
        f"dy/dx={x.grad.item() if x.grad is not None else None}"
    )


def example_chain_rule() -> None:
    a = tx.tensor(1.5, dtype=tx.FLOAT64, requires_grad=True)
    b = tx.tensor(-0.5, dtype=tx.FLOAT64, requires_grad=True)
    z = (a * b).tanh() + a.exp()
    z.backward()
    print(
        f"[chain rule] dz/da={a.grad.item() if a.grad is not None else None:.6f}, "
        f"dz/db={b.grad.item() if b.grad is not None else None:.6f}"
    )


def example_accumulation() -> None:
    x = tx.tensor([1.0, 2.0, 3.0], dtype=tx.FLOAT64, requires_grad=True)
    for step in range(2):
        (x * x).sum().backward()
        print(
            f"[accumulation] step={step}, "
            f"grad={x.grad.tolist() if x.grad is not None else None}"
        )
    x.zero_grad()


def example_linear_regression() -> None:
    rng = tx.create_generator(7)
    x = tx.randn(32, 1, dtype=tx.FLOAT64, generator=rng)
    y = x * 3.0 - 1.2
    w = tx.tensor([[0.0]], dtype=tx.FLOAT64, requires_grad=True)
    b = tx.tensor(0.0, dtype=tx.FLOAT64, requires_grad=True)
    lr = 0.2
    for _ in range(60):
        loss = ((x @ w + b - y) ** 2).mean()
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
    print(
        f"[linear regression] learned w={w.item():.4f} (3.0), b={b.item():.4f} (-1.2)"
    )


if __name__ == "__main__":
    example_scalar_ad()
    example_chain_rule()
    example_accumulation()
    example_linear_regression()
