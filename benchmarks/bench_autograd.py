"""Focused CPU benchmarks for Phase 03 reverse-mode autograd."""

from __future__ import annotations

import platform
import time

import numpy as np

import tensorix as tx


def main() -> None:
    print("=== TENSORIX Phase 03 Autograd Benchmarks ===")
    print(f"Python:   {platform.python_version()}")
    print(f"NumPy:    {np.__version__}")
    print(f"TENSORIX: {tx.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"CPU:      {platform.processor() or 'unknown'}")
    print()

    dtype = tx.FLOAT32
    shape = (256, 256)
    reps = 30
    rng = tx.create_generator(123)
    a = tx.randn(shape, dtype=dtype, generator=rng, requires_grad=True)
    b = tx.randn(shape, dtype=dtype, generator=rng, requires_grad=True)

    # 1. Forward without grad tracking
    with tx.no_grad():
        for _ in range(5):
            _ = (a @ b).sum()
        t0 = time.perf_counter()
        for _ in range(reps):
            _ = (a @ b).sum()
        fwd_no_grad_ms = ((time.perf_counter() - t0) / reps) * 1000.0

    # 2. Forward with grad tracking + 3. Backward pass
    fwd_times: list[float] = []
    bwd_times: list[float] = []
    for _ in range(reps):
        a.zero_grad()
        b.zero_grad()
        t0 = time.perf_counter()
        loss = (a @ b).sum()
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
        fwd_times.append((t1 - t0) * 1000.0)
        bwd_times.append((t2 - t1) * 1000.0)

    # 4. Deep graph traversal (depth=1000 scalar chain)
    depth = 1000
    t0 = time.perf_counter()
    x = tx.tensor(1.0, dtype=tx.FLOAT64, requires_grad=True)
    y = x
    for _ in range(depth):
        y = y + 1.0
    t1 = time.perf_counter()
    y.backward()
    t2 = time.perf_counter()
    deep_fwd_ms = (t1 - t0) * 1000.0
    deep_bwd_ms = (t2 - t1) * 1000.0

    # 5. Repeated graph creation and release
    small_a = tx.randn(32, 32, dtype=dtype, generator=rng, requires_grad=True)
    small_b = tx.randn(32, 32, dtype=dtype, generator=rng, requires_grad=True)
    loop_reps = 100
    t0 = time.perf_counter()
    for _ in range(loop_reps):
        small_a.zero_grad()
        small_b.zero_grad()
        loss = (small_a @ small_b).mean()
        loss.backward()
    cycle_ms = ((time.perf_counter() - t0) / loop_reps) * 1000.0

    print(
        f"forward (no_grad, {shape}, {dtype.name}, reps={reps}): "
        f"{fwd_no_grad_ms:.4f} ms"
    )
    print(
        f"forward (with grad, {shape}, {dtype.name}, reps={reps}): "
        f"{sum(fwd_times) / reps:.4f} ms"
    )
    print(
        f"backward ({shape}, {dtype.name}, reps={reps}):           "
        f"{sum(bwd_times) / reps:.4f} ms"
    )
    print(f"deep graph forward (depth={depth}, float64):         {deep_fwd_ms:.4f} ms")
    print(f"deep graph backward (depth={depth}, float64):        {deep_bwd_ms:.4f} ms")
    print(
        f"create+backward+release ((32, 32), reps={loop_reps}): {cycle_ms:.4f} ms/iter"
    )


if __name__ == "__main__":
    main()
