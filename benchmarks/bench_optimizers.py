"""Focused CPU benchmark for TENSORIX optimizer step() performance."""

from __future__ import annotations

import platform
import time

import numpy as np

import tensorix as tx
from tensorix import nn, optim


def main() -> None:
    print("=== TENSORIX Phase 05 Optimizer Step Benchmarks ===")
    print(f"Python:   {platform.python_version()}")
    print(f"NumPy:    {np.__version__}")
    print(f"TENSORIX: {tx.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"CPU:      {platform.processor() or 'unknown'}")
    print()

    dtype = tx.FLOAT32
    shape = (512, 512)
    reps = 50
    rng = tx.create_generator(7)
    grad_arr = rng.standard_normal(shape).astype(np.float32)

    configs: list[tuple[str, type[optim.Optimizer], dict[str, object]]] = [
        ("SGD (mu=0.9)", optim.SGD, {"lr": 0.01, "momentum": 0.9}),
        ("Adam", optim.Adam, {"lr": 0.001}),
        ("AdamW", optim.AdamW, {"lr": 0.001, "weight_decay": 0.01}),
        ("RMSprop", optim.RMSprop, {"lr": 0.001}),
        ("Adagrad", optim.Adagrad, {"lr": 0.01}),
    ]

    print(f"Config: param shape={shape}, dtype={dtype.name}, reps={reps}")
    for name, cls, kwargs in configs:
        p = nn.Parameter(rng.standard_normal(shape).astype(np.float32), dtype=dtype)
        p._grad = tx.tensor(grad_arr, dtype=dtype)
        opt = cls([p], **kwargs)
        # Warmup
        for _ in range(5):
            opt.step()
        t0 = time.perf_counter()
        for _ in range(reps):
            opt.step()
        ms = ((time.perf_counter() - t0) / reps) * 1000.0
        print(f"  {name:<14} {ms:>8.4f} ms/step")


if __name__ == "__main__":
    main()
