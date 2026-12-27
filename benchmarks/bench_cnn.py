"""Focused CPU benchmark for Conv2d, pooling, and CNN training throughput."""

from __future__ import annotations

import platform
import time

import numpy as np

import tensorix as tx
from tensorix import data, losses, nn, optim, training


def main() -> None:
    print("=== TENSORIX Phase 07 CNN Benchmarks ===")
    print(f"Python:   {platform.python_version()}")
    print(f"NumPy:    {np.__version__}")
    print(f"TENSORIX: {tx.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"CPU:      {platform.processor() or 'unknown'}")
    print()

    dtype = tx.FLOAT32
    rng = tx.create_generator(7)
    x = tx.randn(16, 3, 28, 28, dtype=dtype, generator=rng, requires_grad=True)
    conv = nn.Conv2d(3, 8, kernel_size=3, padding=1, dtype=dtype, generator=rng)
    pool = nn.MaxPool2d(2)
    reps = 20

    # Conv2d forward/backward
    fwd_c: list[float] = []
    bwd_c: list[float] = []
    for _ in range(reps):
        x.zero_grad()
        conv.zero_grad()
        t0 = time.perf_counter()
        out = conv(x)
        t1 = time.perf_counter()
        out.sum().backward()
        t2 = time.perf_counter()
        fwd_c.append((t1 - t0) * 1000.0)
        bwd_c.append((t2 - t1) * 1000.0)

    # MaxPool2d forward/backward
    fwd_p: list[float] = []
    bwd_p: list[float] = []
    for _ in range(reps):
        x.zero_grad()
        t0 = time.perf_counter()
        out = pool(x)
        t1 = time.perf_counter()
        out.sum().backward()
        t2 = time.perf_counter()
        fwd_p.append((t1 - t0) * 1000.0)
        bwd_p.append((t2 - t1) * 1000.0)

    # Estimated single-chunk im2col bytes for (16, 3, 28, 28) with 3x3 kernel
    im2col_bytes = 16 * 3 * 3 * 3 * 28 * 28 * np.dtype(np.float32).itemsize

    print(f"Input: (16, 3, 28, 28), dtype={dtype.name}, reps={reps}")
    print(
        f"Conv2d(3->8, k=3, p=1): fwd={sum(fwd_c) / reps:.3f} ms, "
        f"bwd={sum(bwd_c) / reps:.3f} ms, im2col_est={im2col_bytes / 1024:.1f} KiB"
    )
    print(
        f"MaxPool2d(2):           fwd={sum(fwd_p) / reps:.3f} ms, "
        f"bwd={sum(bwd_p) / reps:.3f} ms"
    )

    # Small image training throughput
    imgs = tx.randn(64, 1, 16, 16, dtype=dtype, generator=rng)
    lbls = tx.randint(0, 3, (64,), dtype=tx.INT64, generator=rng)
    loader = data.DataLoader(data.TensorDataset(imgs, lbls), batch_size=16)
    model = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1, dtype=dtype, generator=rng),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 3, dtype=dtype, generator=rng),
    )
    trainer = training.Trainer(
        model, losses.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=0.01)
    )
    t0 = time.perf_counter()
    trainer.fit(loader, epochs=5)
    elapsed = time.perf_counter() - t0
    print(
        f"Training throughput (64 imgs, 1x16x16, 5 epochs): "
        f"{(64 * 5) / elapsed:.1f} imgs/s ({elapsed:.3f} s total)"
    )


if __name__ == "__main__":
    main()
