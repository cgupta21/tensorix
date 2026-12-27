"""CPU benchmarks for dense neural network forward and backward passes."""

from __future__ import annotations

import platform
import time

import numpy as np

import tensorix as tx
from tensorix import nn


def main() -> None:
    print("=== TENSORIX Phase 04 Neural Network Benchmarks ===")
    print(f"Python:   {platform.python_version()}")
    print(f"NumPy:    {np.__version__}")
    print(f"TENSORIX: {tx.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"CPU:      {platform.processor() or 'unknown'}")
    print()

    dtype = tx.FLOAT32
    batch_size = 64
    in_dim = 256
    hidden_dim = 512
    out_dim = 10
    reps = 40
    rng = tx.create_generator(7)

    model = nn.Sequential(
        nn.Linear(in_dim, hidden_dim, dtype=dtype, generator=rng),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim, dtype=dtype, generator=rng),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim, dtype=dtype, generator=rng),
    )
    x = tx.randn(batch_size, in_dim, dtype=dtype, generator=rng)

    # Warmup
    for _ in range(5):
        model.zero_grad()
        model(x).sum().backward()

    with tx.no_grad():
        t0 = time.perf_counter()
        for _ in range(reps):
            _ = model(x)
        fwd_no_grad_ms = ((time.perf_counter() - t0) / reps) * 1000.0

    fwd_times: list[float] = []
    bwd_times: list[float] = []
    for _ in range(reps):
        model.zero_grad()
        t0 = time.perf_counter()
        loss = model(x).mean()
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
        fwd_times.append((t1 - t0) * 1000.0)
        bwd_times.append((t2 - t1) * 1000.0)

    print(
        f"Config: batch={batch_size}, dims=[{in_dim}, {hidden_dim}, {hidden_dim}, "
        f"{out_dim}], dtype={dtype.name}, reps={reps}"
    )
    print(f"Parameters: {model.count_parameters():,}")
    print(f"forward (no_grad):   {fwd_no_grad_ms:.4f} ms")
    print(f"forward (with grad): {sum(fwd_times) / reps:.4f} ms")
    print(f"backward:            {sum(bwd_times) / reps:.4f} ms")


if __name__ == "__main__":
    main()
