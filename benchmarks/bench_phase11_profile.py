"""Phase 11 performance, memory, and graph-release profiling benchmark."""

from __future__ import annotations

import gc
import platform
import time
import tracemalloc

import numpy as np

import tensorix as tx
from tensorix import data, losses, nn, optim, training


def main() -> None:
    print("=== TENSORIX Phase 11 Performance & Memory Profile ===")
    print(f"Python:   {platform.python_version()}")
    print(f"NumPy:    {np.__version__}")
    print(f"TENSORIX: {tx.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"CPU:      {platform.processor() or 'unknown'}")
    print()

    tracemalloc.start()
    rng = tx.create_generator(7)

    # 1. Repeated graph creation & release leak check
    a = tx.randn(64, 64, dtype=tx.FLOAT32, generator=rng, requires_grad=True)
    b = tx.randn(64, 64, dtype=tx.FLOAT32, generator=rng, requires_grad=True)
    for _ in range(10):
        a.zero_grad()
        b.zero_grad()
        ((a @ b).tanh().mean()).backward()
    gc.collect()
    cur_start, _ = tracemalloc.get_traced_memory()

    for _ in range(200):
        a.zero_grad()
        b.zero_grad()
        ((a @ b).tanh().mean()).backward()
    gc.collect()
    cur_end, peak_graph = tracemalloc.get_traced_memory()
    print(
        f"Graph leak check (200 iters, 64x64): "
        f"delta={(cur_end - cur_start) / 1024:.2f} KiB, "
        f"peak={peak_graph / 1024:.2f} KiB"
    )

    # 2. Dense training throughput
    x = tx.randn(512, 64, dtype=tx.FLOAT32, generator=rng)
    y = tx.randint(0, 10, (512,), dtype=tx.INT64, generator=rng)
    loader = data.DataLoader(data.TensorDataset(x, y), batch_size=64)
    mlp = nn.Sequential(
        nn.Linear(64, 128, generator=rng),
        nn.ReLU(),
        nn.Linear(128, 10, generator=rng),
    )
    trainer = training.Trainer(
        mlp, losses.CrossEntropyLoss(), optim.Adam(mlp.parameters(), lr=0.01)
    )
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    trainer.fit(loader, epochs=5)
    dense_s = time.perf_counter() - t0
    _, dense_peak = tracemalloc.get_traced_memory()
    print(
        f"Dense MLP (64->128->10, 512x5 ep): "
        f"{(512 * 5) / dense_s:.1f} samples/s | "
        f"peak={dense_peak / (1024 * 1024):.2f} MiB"
    )

    # 3. CNN training throughput
    imgs = tx.randn(128, 1, 28, 28, dtype=tx.FLOAT32, generator=rng)
    lbls = tx.randint(0, 10, (128,), dtype=tx.INT64, generator=rng)
    cloader = data.DataLoader(data.TensorDataset(imgs, lbls), batch_size=32)
    cnn = nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1, generator=rng),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 10, generator=rng),
    )
    ctrainer = training.Trainer(
        cnn, losses.CrossEntropyLoss(), optim.Adam(cnn.parameters(), lr=0.01)
    )
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    ctrainer.fit(cloader, epochs=3)
    cnn_s = time.perf_counter() - t0
    _, cnn_peak = tracemalloc.get_traced_memory()
    print(
        f"CNN (1->8->pool->gap->10, 128x3 ep): "
        f"{(128 * 3) / cnn_s:.1f} imgs/s | peak={cnn_peak / (1024 * 1024):.2f} MiB"
    )
    tracemalloc.stop()


if __name__ == "__main__":
    main()
