"""Unit tests for extended classification and regression metrics."""

from __future__ import annotations

import numpy as np
import pytest

import tensorix as tx
from tensorix import metrics
from tensorix.exceptions import ConfigurationError


@pytest.mark.unit
def test_confusion_matrix_prf1_and_classification_report() -> None:
    # 3-class logits (predicts [0, 1, 1, 2, 0]) vs true [0, 1, 2, 2, 0]
    logits = tx.tensor(
        [
            [5.0, 1.0, 0.0],
            [0.0, 5.0, 1.0],
            [0.0, 5.0, 1.0],
            [0.0, 1.0, 5.0],
            [5.0, 0.0, 1.0],
        ],
        dtype=tx.FLOAT64,
    )
    targets = tx.tensor([0, 1, 2, 2, 0], dtype=tx.INT64)

    cm = metrics.confusion_matrix(logits, targets, num_classes=3)
    # Row 0: true 0 -> [2, 0, 0]; Row 1: true 1 -> [0, 1, 0]; Row 2: true 2 -> [0, 1, 1]
    expected_cm = np.array([[2, 0, 0], [0, 1, 0], [0, 1, 1]])
    np.testing.assert_array_equal(cm, expected_cm)

    p_m, r_m, f_m = metrics.precision_recall_f1(logits, targets, average="macro")
    assert p_m == pytest.approx((1.0 + 0.5 + 1.0) / 3.0)
    assert r_m == pytest.approx((1.0 + 1.0 + 0.5) / 3.0)
    assert f_m == pytest.approx((1.0 + 2.0 / 3.0 + 2.0 / 3.0) / 3.0)

    p_mic, r_mic, f_mic = metrics.precision_recall_f1(logits, targets, average="micro")
    assert p_mic == pytest.approx(0.8)
    assert r_mic == pytest.approx(0.8)
    assert f_mic == pytest.approx(0.8)

    w_f1 = metrics.f1_score(logits, targets, average="weighted")
    assert w_f1 == pytest.approx((2 * 1.0 + 1 * (2 / 3) + 2 * (2 / 3)) / 5.0)

    rep = metrics.classification_report(logits, targets, num_classes=3)
    assert rep["accuracy"] == pytest.approx(0.8)
    assert rep["support"] == 5

    # Binary averaging
    b_probs = tx.tensor([0.1, 0.9, 0.8, 0.2], dtype=tx.FLOAT64)
    b_tgt = tx.tensor([0, 1, 0, 0], dtype=tx.INT64)
    bp = metrics.precision_score(b_probs, b_tgt, average="binary")
    br = metrics.recall_score(b_probs, b_tgt, average="binary")
    assert bp == pytest.approx(0.5)
    assert br == pytest.approx(1.0)

    with pytest.raises(ConfigurationError):
        metrics.precision_recall_f1(logits, targets, average="invalid")


@pytest.mark.unit
def test_mse_and_r2_score() -> None:
    y = tx.tensor([1.0, 2.0, 3.0, 4.0], dtype=tx.FLOAT64)
    y_hat = tx.tensor([1.0, 2.0, 3.0, 4.0], dtype=tx.FLOAT64)
    assert metrics.mse(y_hat, y) == pytest.approx(0.0)
    assert metrics.r2_score(y_hat, y) == pytest.approx(1.0)

    mean_pred = tx.tensor([2.5, 2.5, 2.5, 2.5], dtype=tx.FLOAT64)
    assert metrics.r2_score(mean_pred, y) == pytest.approx(0.0)

    # Constant target edge case
    c = tx.tensor([5.0, 5.0], dtype=tx.FLOAT64)
    assert metrics.r2_score(c, c) == 1.0
    assert np.isnan(metrics.r2_score(tx.tensor([4.0, 5.0], dtype=tx.FLOAT64), c))
