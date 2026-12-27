"""Compare SGD, Adam, AdamW, RMSprop, and Adagrad on identical XOR setup."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

import tensorix as tx
from tensorix import losses, nn, optim


def _build_model(seed: int) -> nn.Sequential:
    rng = tx.create_generator(seed)
    return nn.Sequential(
        nn.Linear(2, 8, dtype=tx.FLOAT64, generator=rng),
        nn.Tanh(),
        nn.Linear(8, 1, dtype=tx.FLOAT64, generator=rng),
        nn.Sigmoid(),
    )


def main() -> None:
    seed = 42
    steps = 300
    x = tx.tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=tx.FLOAT64,
    )
    y = tx.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=tx.FLOAT64)
    criterion = losses.MSELoss()

    builders: list[tuple[str, Callable[[nn.Module], optim.Optimizer]]] = [
        ("SGD (mu=0.9)", lambda m: optim.SGD(m.parameters(), lr=0.2, momentum=0.9)),
        ("Adam", lambda m: optim.Adam(m.parameters(), lr=0.05)),
        ("AdamW", lambda m: optim.AdamW(m.parameters(), lr=0.05, weight_decay=0.01)),
        ("RMSprop", lambda m: optim.RMSprop(m.parameters(), lr=0.02)),
        ("Adagrad", lambda m: optim.Adagrad(m.parameters(), lr=0.2)),
    ]

    print("=== TENSORIX Optimizer Comparison (XOR, identical init) ===")
    print(f"Seed={seed}, steps={steps}, dtype=float64")
    print(
        f"{'Optimizer':<14} {'Init':>8} {'@100':>8} {'@200':>8} "
        f"{'Final':>8} {'Acc':>7} {'Time (ms)':>10}"
    )
    print("-" * 71)
    for name, make_opt in builders:
        model = _build_model(seed)
        opt = make_opt(model)
        curve: dict[int, float] = {}
        t0 = time.perf_counter()
        for step in range(steps):
            loss = criterion(model(x), y)
            if step in (0, 100, 200, steps - 1):
                curve[step] = float(loss.item())
            opt.zero_grad()
            loss.backward()
            opt.step()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        preds = (model(x).numpy().ravel() >= 0.5).astype(np.float64)
        acc = float(np.mean(preds == y.numpy().ravel())) * 100.0
        print(
            f"{name:<14} {curve[0]:>8.4f} {curve[100]:>8.4f} {curve[200]:>8.4f} "
            f"{curve[steps - 1]:>8.4f} {acc:>6.1f}% {elapsed_ms:>10.2f}"
        )


if __name__ == "__main__":
    main()
