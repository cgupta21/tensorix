"""Train a TENSORIX CNN on deterministic synthetic stripe patterns."""

from __future__ import annotations

import numpy as np

import tensorix as tx
from tensorix import data, losses, metrics, nn, optim, training


def _make_dataset(n_per_class: int, seed: int) -> data.TensorDataset:
    rng = tx.create_generator(seed)
    xs = []
    ys = []
    for _ in range(n_per_class):
        h_img = np.zeros((1, 8, 8), dtype=np.float32)
        h_img[0, ::2, :] = 1.0
        h_img += 0.1 * rng.standard_normal((1, 8, 8)).astype(np.float32)
        xs.append(h_img)
        ys.append(0)

        v_img = np.zeros((1, 8, 8), dtype=np.float32)
        v_img[0, :, ::2] = 1.0
        v_img += 0.1 * rng.standard_normal((1, 8, 8)).astype(np.float32)
        xs.append(v_img)
        ys.append(1)

    return data.TensorDataset(
        tx.tensor(np.stack(xs, axis=0)),
        tx.tensor(np.array(ys, dtype=np.int64)),
    )


def main() -> None:
    train_ds = _make_dataset(40, seed=1)
    val_ds = _make_dataset(15, seed=2)
    train_loader = data.DataLoader(train_ds, batch_size=16, shuffle=True, seed=10)
    val_loader = data.DataLoader(val_ds, batch_size=15)

    rng = tx.create_generator(7)
    model = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1, generator=rng),
        nn.ReLU(),
        nn.MaxPool2d(2),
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
    )
    res = trainer.fit(train_loader, epochs=12, val_loader=val_loader)
    h = res["history"]
    print("=== Synthetic Image Classifier (Stripes) ===")
    print(f"Train loss: {h['train_loss'][0]:.4f} -> {h['train_loss'][-1]:.4f}")
    print(f"Val loss:   {h['val_loss'][-1]:.4f}")
    print(f"Val acc:    {h['val_acc'][-1] * 100.0:.1f}%")


if __name__ == "__main__":
    main()
