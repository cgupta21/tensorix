"""Compare unregularized vs regularized MLP on identical seeded split."""

from __future__ import annotations

import numpy as np

import tensorix as tx
from tensorix import data, losses, metrics, nn, optim, training


def main() -> None:
    rng = tx.create_generator(42)
    x = tx.randn(80, 12, dtype=tx.FLOAT64, generator=rng)
    true_w = tx.randn(12, 1, dtype=tx.FLOAT64, generator=rng)
    noise = 0.4 * tx.randn(80, 1, dtype=tx.FLOAT64, generator=rng)
    y = x @ true_w + noise

    train_ds, val_ds = data.random_split(
        data.TensorDataset(x, y), [40, 40], generator=tx.create_generator(1)
    )
    train_loader = data.DataLoader(train_ds, batch_size=16, shuffle=True, seed=9)
    val_loader = data.DataLoader(val_ds, batch_size=40)

    def run_variant(label: str, *, use_reg: bool) -> None:
        tx.set_seed(123)
        g = tx.create_generator(7)
        if use_reg:
            model = nn.Sequential(
                nn.Linear(12, 32, dtype=tx.FLOAT64, generator=g),
                nn.BatchNorm1d(32, dtype=tx.FLOAT64),
                nn.ReLU(),
                nn.Dropout(p=0.2),
                nn.Linear(32, 1, dtype=tx.FLOAT64, generator=g),
            )
            opt = optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.05)
        else:
            model = nn.Sequential(
                nn.Linear(12, 32, dtype=tx.FLOAT64, generator=g),
                nn.ReLU(),
                nn.Linear(32, 1, dtype=tx.FLOAT64, generator=g),
            )
            opt = optim.Adam(model.parameters(), lr=0.05)
        es = training.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        )
        tr = training.Trainer(
            model,
            losses.MSELoss(),
            opt,
            metrics={"r2": metrics.r2_score},
            callbacks=[es],
        )
        res = tr.fit(train_loader, epochs=60, val_loader=val_loader)
        val_stats = tr.evaluate(val_loader)
        print(
            f"[{label:<14}] epochs={res['completed_epoch']:>2} "
            f"val_loss={val_stats['loss']:.4f} val_r2={val_stats['r2']:.4f}"
        )

    print("=== Regularization Comparison (identical seeded split) ===")
    run_variant("Unregularized", use_reg=False)
    run_variant("BN+Drop+AdamW", use_reg=True)
    _ = np


if __name__ == "__main__":
    main()
