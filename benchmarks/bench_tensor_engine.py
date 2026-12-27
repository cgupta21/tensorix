"""Lightweight CPU benchmarks comparing TENSORIX ops against direct NumPy."""

from __future__ import annotations

import platform
import time
from collections.abc import Callable

import numpy as np

import tensorix as tx


def _measure(fn: Callable[[], object], *, warmup: int = 5, reps: int = 50) -> float:
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    elapsed = time.perf_counter() - start
    return (elapsed / reps) * 1000.0  # ms per call


def main() -> None:
    print("=== TENSORIX Phase 02 CPU Benchmarks ===")
    print(f"Python:   {platform.python_version()}")
    print(f"NumPy:    {np.__version__}")
    print(f"TENSORIX: {tx.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"CPU:      {platform.processor() or 'unknown'}")
    print()

    dtype_name = "float32"
    reps = 50
    shape_2d = (512, 512)
    shape_bcast_a = (256, 512)
    shape_bcast_b = (512,)

    rng = tx.create_generator(42)
    t_a = tx.randn(shape_2d, dtype=dtype_name, generator=rng)
    t_b = tx.randn(shape_2d, dtype=dtype_name, generator=rng)
    n_a = t_a.numpy()
    n_b = t_b.numpy()

    t_ba = tx.randn(shape_bcast_a, dtype=dtype_name, generator=rng)
    t_bb = tx.randn(shape_bcast_b, dtype=dtype_name, generator=rng)
    n_ba = t_ba.numpy()
    n_bb = t_bb.numpy()

    cases: list[tuple[str, str, Callable[[], object], Callable[[], object]]] = [
        (
            "creation_zeros",
            str(shape_2d),
            lambda: tx.zeros(shape_2d, dtype=dtype_name),
            lambda: np.zeros(shape_2d, dtype=np.float32),
        ),
        (
            "elementwise_add",
            str(shape_2d),
            lambda: t_a + t_b,
            lambda: n_a + n_b,
        ),
        (
            "elementwise_mul",
            str(shape_2d),
            lambda: t_a * t_b,
            lambda: n_a * n_b,
        ),
        (
            "matmul",
            f"{shape_2d} @ {shape_2d}",
            lambda: t_a @ t_b,
            lambda: n_a @ n_b,
        ),
        (
            "broadcast_add",
            f"{shape_bcast_a} + {shape_bcast_b}",
            lambda: t_ba + t_bb,
            lambda: n_ba + n_bb,
        ),
        (
            "reduction_sum",
            str(shape_2d),
            lambda: t_a.sum(),
            lambda: n_a.sum(),
        ),
        (
            "reduction_mean_axis1",
            str(shape_2d),
            lambda: t_a.mean(axis=1),
            lambda: n_a.mean(axis=1),
        ),
    ]

    header = (
        f"{'Operation':<22} {'Shape':<26} "
        f"{'TENSORIX (ms)':>14} {'NumPy (ms)':>12} {'Ratio':>8}"
    )
    print(header)
    print("-" * len(header))
    for name, shape_desc, tx_fn, np_fn in cases:
        tx_ms = _measure(tx_fn, reps=reps)
        np_ms = _measure(np_fn, reps=reps)
        ratio = tx_ms / np_ms if np_ms > 0 else float("inf")
        print(
            f"{name:<22} {shape_desc:<26} {tx_ms:>14.4f} {np_ms:>12.4f} {ratio:>7.2f}x"
        )
    print()
    print(
        f"Notes: dtype={dtype_name}, warmup=5, reps={reps}. "
        "Lower ratio means lower Python wrapper overhead."
    )


if __name__ == "__main__":
    main()
