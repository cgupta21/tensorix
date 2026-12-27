"""Phase 06 Trainer examples: XOR, synthetic regression, and multiclass."""

from __future__ import annotations

import numpy as np

import tensorix as tx
from tensorix import data, losses, metrics, nn, optim, training


def run_xor() -> None:
    rng = tx.create_generator(42)
    x = tx.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=tx.FLOAT64)
    y = tx.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=tx.FLOAT64)
    loader = data.DataLoader(data.TensorDataset(x, y), batch_size=4)
    model = nn.Sequential(
        nn.Linear(2, 8, dtype=tx.FLOAT64, generator=rng),
        nn.Tanh(),
        nn.Linear(8, 1, dtype=tx.FLOAT64, generator=rng),
        nn.Sigmoid(),
    )
    opt = optim.Adam(model.parameters(), lr=0.05)
    trainer = training.Trainer(
        model, losses.MSELoss(), opt, metrics={"acc": metrics.accuracy}
    )
    res = trainer.fit(loader, epochs=350)
    h = res["history"]
    print(
        f"[XOR] init={h['train_loss'][0]:.4f} final={h['train_loss'][-1]:.5f} "
        f"acc={h['train_acc'][-1] * 100:.1f}%"
    )


def run_regression() -> None:
    rng = tx.create_generator(10)
    x = tx.randn(120, 3, dtype=tx.FLOAT64, generator=rng)
    true_w = tx.tensor([[2.0], [-1.5], [0.8]], dtype=tx.FLOAT64)
    y = x @ true_w + 0.5
    ds = data.TensorDataset(x, y)
    train_ds, val_ds = data.random_split(ds, [96, 24], generator=rng)
    train_loader = data.DataLoader(train_ds, batch_size=16, shuffle=True, seed=1)
    val_loader = data.DataLoader(val_ds, batch_size=24)

    model = nn.Linear(3, 1, dtype=tx.FLOAT64, generator=rng)
    opt = optim.Adam(model.parameters(), lr=0.1)
    sched = optim.CosineAnnealingLR(opt, t_max=40)
    trainer = training.Trainer(
        model,
        losses.MSELoss(),
        opt,
        scheduler=sched,
        metrics={"rmse": metrics.rmse},
    )
    res = trainer.fit(train_loader, epochs=40, val_loader=val_loader)
    h = res["history"]
    print(
        f"[Regression] train={h['train_loss'][-1]:.6f} "
        f"val={h['val_loss'][-1]:.6f} val_rmse={h['val_rmse'][-1]:.5f}"
    )


def run_multiclass() -> None:
    rng = tx.create_generator(7)
    n_per_class = 40
    centers = np.array([[2.0, 0.0], [-1.0, 2.0], [-1.0, -2.0]], dtype=np.float64)
    xs = []
    ys = []
    for cls_idx, center in enumerate(centers):
        pts = center + 0.45 * rng.standard_normal((n_per_class, 2))
        xs.append(pts)
        ys.append(np.full(n_per_class, cls_idx, dtype=np.int64))
    x = tx.tensor(np.concatenate(xs, axis=0), dtype=tx.FLOAT64)
    y = tx.tensor(np.concatenate(ys, axis=0), dtype=tx.INT64)

    ds = data.TensorDataset(x, y)
    train_ds, val_ds = data.random_split(ds, [96, 24], generator=rng)
    train_loader = data.DataLoader(train_ds, batch_size=16, shuffle=True, seed=2)
    val_loader = data.DataLoader(val_ds, batch_size=24)

    model = nn.Sequential(
        nn.Linear(2, 16, dtype=tx.FLOAT64, generator=rng),
        nn.ReLU(),
        nn.Linear(16, 3, dtype=tx.FLOAT64, generator=rng),
    )
    opt = optim.Adam(model.parameters(), lr=0.05)
    trainer = training.Trainer(
        model,
        losses.CrossEntropyLoss(),
        opt,
        metrics={"acc": metrics.accuracy},
    )
    res = trainer.fit(train_loader, epochs=40, val_loader=val_loader)
    h = res["history"]
    print(
        f"[Multiclass] val_loss={h['val_loss'][-1]:.4f} "
        f"val_acc={h['val_acc'][-1] * 100:.1f}%"
    )


if __name__ == "__main__":
    run_xor()
    run_regression()
    run_multiclass()
