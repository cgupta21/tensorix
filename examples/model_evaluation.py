"""Dataset-level classification and regression metrics demo (Phase 08)."""

from __future__ import annotations

import tensorix as tx
from tensorix import metrics


def main() -> None:
    logits = tx.tensor(
        [
            [4.0, 1.0, 0.2],
            [0.3, 3.8, 0.1],
            [0.2, 2.5, 1.0],
            [0.1, 0.4, 4.2],
            [3.1, 0.9, 0.0],
            [0.5, 0.2, 2.9],
        ],
        dtype=tx.FLOAT64,
    )
    targets = tx.tensor([0, 1, 2, 2, 0, 2], dtype=tx.INT64)
    cm = metrics.confusion_matrix(logits, targets, num_classes=3)
    report = metrics.classification_report(logits, targets, num_classes=3)
    print("Confusion Matrix:\n", cm)
    print("Accuracy:", f"{report['accuracy'] * 100.0:.1f}%")
    print("Macro Avg:", report["macro_avg"])
    print("Weighted Avg:", report["weighted_avg"])

    y_true = tx.tensor([1.0, 2.5, 3.0, 4.5], dtype=tx.FLOAT64)
    y_pred = tx.tensor([1.1, 2.3, 3.2, 4.4], dtype=tx.FLOAT64)
    print(
        f"Regression: MSE={metrics.mse(y_pred, y_true):.4f}, "
        f"MAE={metrics.mae(y_pred, y_true):.4f}, "
        f"RMSE={metrics.rmse(y_pred, y_true):.4f}, "
        f"R2={metrics.r2_score(y_pred, y_true):.4f}"
    )


if __name__ == "__main__":
    main()
