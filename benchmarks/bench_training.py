"""Focused CPU training throughput benchmark (Phase 06)."""

from __future__ import annotations

import platform
import time

import numpy as np

import tensorix as tx
from tensorix import data, losses, nn, optim, training


def main() -> None:
    print("=== TENSORIX Phase 06 Training Throughput Benchmark ===")
    print(f"Python:   {platform.python_version()}")
    print(f"NumPy:    {np.__version__}")
    print(f"TENSORIX: {tx.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"CPU:      {platform.processor() or 'unknown'}")
    print()

    rng = tx.create_generator(1)
    n_samples = 512
    batch_size = 64
    epochs = 10
    x = tx.randn(n_samples, 32, dtype=tx.FLOAT32, generator=rng)
    y = tx.randint(0, 4, (n_samples,), dtype=tx.INT64, generator=rng)
    loader = data.DataLoader(
        data.TensorDataset(x, y), batch_size=batch_size, shuffle=True, seed=42
    )

    model = nn.Sequential(
        nn.Linear(32, 64, dtype=tx.FLOAT32, generator=rng),
        nn.ReLU(),
        nn.Linear(64, 4, dtype=tx.FLOAT32, generator=rng),
    )
    opt = optim.Adam(model.parameters(), lr=0.01)
    trainer = training.Trainer(model, losses.CrossEntropyLoss(), opt)

    t0 = time.perf_counter()
    trainer.fit(loader, epochs=epochs)
    elapsed = time.perf_counter() - t0
    samples_per_sec = (n_samples * epochs) / elapsed
    ms_per_epoch = (elapsed / epochs) * 1000.0
    print(
        f"Config: samples={n_samples}, batch={batch_size}, epochs={epochs}, "
        "MLP 32->64->4, float32"
    )
    print(f"Total time:   {elapsed:.3f} s")
    print(f"Time/epoch:   {ms_per_epoch:.2f} ms")
    print(f"Throughput:   {samples_per_sec:.1f} samples/s")


if __name__ == "__main__":
    main()
