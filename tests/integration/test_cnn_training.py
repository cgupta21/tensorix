"""Integration test: synthetic image CNN training & checkpoint round-trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import tensorix as tx
from tensorix import data, losses, metrics, nn, optim, serialization, training


def _make_stripes(n_per_class: int, seed: int) -> tuple[tx.Tensor, tx.Tensor]:
    rng = tx.create_generator(seed)
    xs = []
    ys = []
    for _ in range(n_per_class):
        # Class 0: horizontal stripes
        h_img = np.zeros((1, 8, 8), dtype=np.float32)
        h_img[0, ::2, :] = 1.0
        h_img += 0.05 * rng.standard_normal((1, 8, 8)).astype(np.float32)
        xs.append(h_img)
        ys.append(0)
        # Class 1: vertical stripes
        v_img = np.zeros((1, 8, 8), dtype=np.float32)
        v_img[0, :, ::2] = 1.0
        v_img += 0.05 * rng.standard_normal((1, 8, 8)).astype(np.float32)
        xs.append(v_img)
        ys.append(1)
    return tx.tensor(np.stack(xs, axis=0)), tx.tensor(np.array(ys, dtype=np.int64))


@pytest.mark.integration
def test_cnn_trains_on_synthetic_stripes_and_checkpoints(tmp_path: Path) -> None:
    x, y = _make_stripes(20, seed=42)
    ds = data.TensorDataset(x, y)
    train_ds, val_ds = data.random_split(ds, [30, 10], generator=tx.create_generator(1))
    train_loader = data.DataLoader(train_ds, batch_size=8, shuffle=True, seed=5)
    val_loader = data.DataLoader(val_ds, batch_size=5)

    rng = tx.create_generator(7)
    model = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1, generator=rng),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 2, generator=rng),
    )
    opt = optim.Adam(model.parameters(), lr=0.05)
    trainer = training.Trainer(
        model,
        losses.CrossEntropyLoss(),
        opt,
        metrics={"acc": metrics.accuracy},
        accumulation_steps=2,
    )
    res = trainer.fit(train_loader, epochs=12, val_loader=val_loader)
    assert res["history"]["val_acc"][-1] >= 0.9

    # Checkpoint round-trip preserves exact predictions.
    ckpt_dir = tmp_path / "cnn_ckpt"
    serialization.save_checkpoint(
        ckpt_dir,
        model=model,
        optimizer=opt,
        completed_epoch=res["completed_epoch"],
        history=res["history"],
    )
    restored = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1, generator=tx.create_generator(99)),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 2, generator=tx.create_generator(99)),
    )
    opt2 = optim.Adam(restored.parameters(), lr=0.001)
    serialization.load_checkpoint(ckpt_dir, model=restored, optimizer=opt2)
    np.testing.assert_array_equal(
        trainer.predict(val_loader).numpy(),
        training.Trainer(restored, losses.CrossEntropyLoss(), opt2)
        .predict(val_loader)
        .numpy(),
    )
