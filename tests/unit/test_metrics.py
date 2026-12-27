"""Unit tests for evaluation metrics (accuracy, mae, rmse)."""

from __future__ import annotations

import numpy as np
import pytest

import tensorix as tx
from tensorix import metrics
from tensorix.exceptions import ShapeError


@pytest.mark.unit
def test_accuracy_binary_and_multiclass() -> None:
    probs = tx.tensor([[0.1], [0.8], [0.6], [0.2]], dtype=tx.FLOAT64)
    targets = tx.tensor([[0.0], [1.0], [0.0], [0.0]], dtype=tx.FLOAT64)
    assert metrics.accuracy(probs, targets) == pytest.approx(0.75)

    logits = tx.tensor(
        [[2.0, 0.5, -1.0], [0.1, 1.5, 0.2], [-1.0, 0.0, 3.0]],
        dtype=tx.FLOAT64,
    )
    labels = tx.tensor([0, 2, 2], dtype=tx.INT64)
    assert metrics.accuracy(logits, labels) == pytest.approx(2.0 / 3.0)

    assert metrics.accuracy(tx.zeros(0), tx.zeros(0)) == 0.0
    with pytest.raises(ShapeError):
        metrics.accuracy(tx.zeros(3), tx.zeros(4))


@pytest.mark.unit
def test_mae_and_rmse() -> None:
    pred = tx.tensor([1.0, 2.0, 3.0], dtype=tx.FLOAT64)
    tgt = tx.tensor([1.0, 4.0, 0.0], dtype=tx.FLOAT64)
    assert metrics.mae(pred, tgt) == pytest.approx(5.0 / 3.0)
    assert metrics.rmse(pred, tgt) == pytest.approx(np.sqrt(13.0 / 3.0))

    assert np.isnan(metrics.mae(tx.zeros(0), tx.zeros(0)))
    assert np.isnan(metrics.rmse(tx.zeros(0), tx.zeros(0)))
    with pytest.raises(ShapeError):
        metrics.mae(tx.zeros(2), tx.zeros(3))
    with pytest.raises(ShapeError):
        metrics.rmse(tx.zeros(2), tx.zeros(3))
