"""Safe pickle-free model save/load example (Phase 08)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

import tensorix as tx
from tensorix import nn, serialization


def main() -> None:
    rng = tx.create_generator(1)
    model = nn.Sequential(
        nn.Linear(4, 8, generator=rng),
        nn.LayerNorm(8),
        nn.GELU(),
        nn.Linear(8, 2, generator=rng),
    )
    model.eval()
    x = tx.randn(3, 4, generator=rng)
    pred_before = model(x).numpy()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "demo_model"
        serialization.save_model(model, path)
        loaded = serialization.load_model(path)
        loaded.eval()
        pred_after = loaded(x).numpy()
        max_diff = float(np.max(np.abs(pred_before - pred_after)))
        print(f"Saved & reloaded model from {path.name}; max_diff={max_diff:.3e}")


if __name__ == "__main__":
    main()
