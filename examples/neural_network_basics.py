"""Basic neural network usage example (Phase 04)."""

from __future__ import annotations

import tensorix as tx
from tensorix import nn


def main() -> None:
    rng = tx.create_generator(2026)
    model = nn.Sequential(
        nn.Linear(4, 8, generator=rng),
        nn.GELU(),
        nn.Linear(8, 3, generator=rng),
        nn.LogSoftmax(axis=-1),
    )
    print(model)
    print(f"Total parameters: {model.count_parameters()}")

    x = tx.randn(5, 4, generator=rng)
    out = model(x)
    loss = out.mean()
    model.zero_grad()
    loss.backward()

    print(f"Output shape: {out.shape}, dtype: {out.dtype.name}")
    for name, param in model.named_parameters():
        grad_norm = (
            float((param.grad * param.grad).sum().sqrt().item())
            if param.grad is not None
            else 0.0
        )
        print(f"  {name:<16} shape={param.shape!s:<10} grad_norm={grad_norm:.6f}")


if __name__ == "__main__":
    main()
