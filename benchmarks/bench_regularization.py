"""CPU benchmarks for Dropout, BatchNorm, and LayerNorm forward/backward."""

from __future__ import annotations

import platform
import time

import numpy as np

import tensorix as tx
from tensorix import nn


def _bench_layer(layer: nn.Module, x: tx.Tensor, reps: int = 30) -> tuple[float, float]:
    fwd: list[float] = []
    bwd: list[float] = []
    for _ in range(reps):
        x.zero_grad()
        layer.zero_grad()
        t0 = time.perf_counter()
        out = layer(x)
        t1 = time.perf_counter()
        out.sum().backward()
        t2 = time.perf_counter()
        fwd.append((t1 - t0) * 1000.0)
        bwd.append((t2 - t1) * 1000.0)
    return sum(fwd) / reps, sum(bwd) / reps


def main() -> None:
    print("=== TENSORIX Phase 08 Regularization & Norm Benchmarks ===")
    print(f"Python:   {platform.python_version()}")
    print(f"NumPy:    {np.__version__}")
    print(f"TENSORIX: {tx.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"CPU:      {platform.processor() or 'unknown'}")
    print()

    rng = tx.create_generator(7)
    x_2d = tx.randn(64, 256, dtype=tx.FLOAT32, generator=rng, requires_grad=True)
    x_4d = tx.randn(16, 16, 16, 16, dtype=tx.FLOAT32, generator=rng, requires_grad=True)

    for name, layer, inp in (
        ("Dropout(0.5) (64,256)", nn.Dropout(0.5), x_2d),
        ("BatchNorm1d(256)", nn.BatchNorm1d(256), x_2d),
        ("LayerNorm(256)", nn.LayerNorm(256), x_2d),
        ("BatchNorm2d(16)", nn.BatchNorm2d(16), x_4d),
        ("Dropout2d(0.5) (16,16,16,16)", nn.Dropout2d(0.5), x_4d),
    ):
        f_ms, b_ms = _bench_layer(layer, inp)
        print(f"  {name:<30} fwd={f_ms:.4f} ms  bwd={b_ms:.4f} ms")


if __name__ == "__main__":
    main()
