"""Dataset-level classification and regression evaluation metrics for TENSORIX."""

from __future__ import annotations

from typing import Any

import numpy as np

from tensorix.core.tensor import Tensor
from tensorix.exceptions import ConfigurationError, ShapeError

__all__ = [
    "accuracy",
    "classification_report",
    "confusion_matrix",
    "f1_score",
    "mae",
    "mse",
    "precision_recall_f1",
    "precision_score",
    "r2_score",
    "recall_score",
    "rmse",
]


def _extract_labels(
    preds: Tensor, targets: Tensor
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], bool]:
    p_arr = preds._data
    t_arr = targets._data
    if p_arr.ndim == 2 and p_arr.shape[1] > 1:
        pred_cls = np.argmax(p_arr, axis=1).astype(np.int64)
        tgt_cls = t_arr.ravel().astype(np.int64)
        is_binary = False
    else:
        pred_cls = (p_arr.ravel() >= 0.5).astype(np.int64)
        tgt_cls = t_arr.ravel().astype(np.int64)
        is_binary = True
    if pred_cls.shape != tgt_cls.shape:
        raise ShapeError(
            f"Metric shape mismatch: preds {preds.shape} vs targets {targets.shape}."
        )
    return pred_cls, tgt_cls, is_binary


def accuracy(preds: Tensor, targets: Tensor) -> float:
    """Compute classification accuracy for binary or multiclass outputs."""
    pred_cls, tgt_cls, _ = _extract_labels(preds, targets)
    if pred_cls.size == 0:
        return 0.0
    return float(np.mean(pred_cls == tgt_cls))


def confusion_matrix(
    preds: Tensor,
    targets: Tensor,
    *,
    num_classes: int | None = None,
) -> np.ndarray[Any, Any]:
    """Compute confusion matrix where rows are true labels and cols are predicted."""
    pred_cls, tgt_cls, is_binary = _extract_labels(preds, targets)
    if num_classes is None:
        if pred_cls.size == 0:
            n_cls = 2 if is_binary else 0
        else:
            max_label = int(max(int(np.max(pred_cls)), int(np.max(tgt_cls))))
            n_cls = max(2 if is_binary else 1, max_label + 1)
    else:
        if num_classes <= 0:
            raise ConfigurationError(f"num_classes must be > 0, got {num_classes}.")
        n_cls = num_classes
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    if pred_cls.size > 0:
        np.add.at(cm, (tgt_cls, pred_cls), 1)
    return cm


def _safe_div(num: float, den: float, zero_division: float) -> float:
    return num / den if den > 0.0 else float(zero_division)


def precision_recall_f1(
    preds: Tensor,
    targets: Tensor,
    *,
    average: str = "macro",
    num_classes: int | None = None,
    zero_division: float = 0.0,
) -> tuple[float, float, float]:
    """Compute precision, recall, and F1 from aggregated confusion matrix."""
    if average not in ("binary", "micro", "macro", "weighted"):
        raise ConfigurationError(
            f"Unsupported average={average!r}; expected 'binary', 'micro', "
            "'macro', or 'weighted'."
        )
    cm = confusion_matrix(preds, targets, num_classes=num_classes)
    n_cls = cm.shape[0]
    if n_cls == 0:
        return (float(zero_division), float(zero_division), float(zero_division))

    tp = np.diag(cm).astype(np.float64)
    fp = np.sum(cm, axis=0).astype(np.float64) - tp
    fn = np.sum(cm, axis=1).astype(np.float64) - tp
    support = np.sum(cm, axis=1).astype(np.float64)

    if average == "binary":
        if n_cls != 2:
            raise ConfigurationError(
                f"average='binary' requires 2 classes, got {n_cls}."
            )
        p = _safe_div(float(tp[1]), float(tp[1] + fp[1]), zero_division)
        r = _safe_div(float(tp[1]), float(tp[1] + fn[1]), zero_division)
        f1 = _safe_div(2.0 * p * r, p + r, zero_division)
        return (p, r, f1)

    if average == "micro":
        tp_s = float(np.sum(tp))
        fp_s = float(np.sum(fp))
        fn_s = float(np.sum(fn))
        p = _safe_div(tp_s, tp_s + fp_s, zero_division)
        r = _safe_div(tp_s, tp_s + fn_s, zero_division)
        f1 = _safe_div(2.0 * p * r, p + r, zero_division)
        return (p, r, f1)

    per_p = np.array(
        [
            _safe_div(float(tp[i]), float(tp[i] + fp[i]), zero_division)
            for i in range(n_cls)
        ]
    )
    per_r = np.array(
        [
            _safe_div(float(tp[i]), float(tp[i] + fn[i]), zero_division)
            for i in range(n_cls)
        ]
    )
    per_f1 = np.array(
        [
            _safe_div(2.0 * per_p[i] * per_r[i], per_p[i] + per_r[i], zero_division)
            for i in range(n_cls)
        ]
    )

    if average == "macro":
        return (float(np.mean(per_p)), float(np.mean(per_r)), float(np.mean(per_f1)))

    total_sup = float(np.sum(support))
    if total_sup == 0.0:
        return (float(zero_division), float(zero_division), float(zero_division))
    weights = support / total_sup
    return (
        float(np.sum(per_p * weights)),
        float(np.sum(per_r * weights)),
        float(np.sum(per_f1 * weights)),
    )


def precision_score(
    preds: Tensor,
    targets: Tensor,
    *,
    average: str = "macro",
    num_classes: int | None = None,
    zero_division: float = 0.0,
) -> float:
    return precision_recall_f1(
        preds,
        targets,
        average=average,
        num_classes=num_classes,
        zero_division=zero_division,
    )[0]


def recall_score(
    preds: Tensor,
    targets: Tensor,
    *,
    average: str = "macro",
    num_classes: int | None = None,
    zero_division: float = 0.0,
) -> float:
    return precision_recall_f1(
        preds,
        targets,
        average=average,
        num_classes=num_classes,
        zero_division=zero_division,
    )[1]


def f1_score(
    preds: Tensor,
    targets: Tensor,
    *,
    average: str = "macro",
    num_classes: int | None = None,
    zero_division: float = 0.0,
) -> float:
    return precision_recall_f1(
        preds,
        targets,
        average=average,
        num_classes=num_classes,
        zero_division=zero_division,
    )[2]


def classification_report(
    preds: Tensor,
    targets: Tensor,
    *,
    num_classes: int | None = None,
    zero_division: float = 0.0,
) -> dict[str, Any]:
    """Return structured per-class and aggregate classification metrics."""
    cm = confusion_matrix(preds, targets, num_classes=num_classes)
    n_cls = cm.shape[0]
    tp = np.diag(cm).astype(np.float64)
    fp = np.sum(cm, axis=0).astype(np.float64) - tp
    fn = np.sum(cm, axis=1).astype(np.float64) - tp
    support = np.sum(cm, axis=1).astype(np.int64)

    per_class: dict[str, dict[str, float | int]] = {}
    for i in range(n_cls):
        p = _safe_div(float(tp[i]), float(tp[i] + fp[i]), zero_division)
        r = _safe_div(float(tp[i]), float(tp[i] + fn[i]), zero_division)
        f1 = _safe_div(2.0 * p * r, p + r, zero_division)
        per_class[str(i)] = {
            "precision": p,
            "recall": r,
            "f1": f1,
            "support": int(support[i]),
        }

    mp, mr, mf = precision_recall_f1(
        preds, targets, average="macro", num_classes=n_cls, zero_division=zero_division
    )
    wp, wr, wf = precision_recall_f1(
        preds,
        targets,
        average="weighted",
        num_classes=n_cls,
        zero_division=zero_division,
    )
    return {
        "per_class": per_class,
        "macro_avg": {"precision": mp, "recall": mr, "f1": mf},
        "weighted_avg": {"precision": wp, "recall": wr, "f1": wf},
        "accuracy": accuracy(preds, targets),
        "support": int(np.sum(support)),
    }


def mse(preds: Tensor, targets: Tensor) -> float:
    """Compute mean squared error."""
    if preds.shape != targets.shape:
        raise ShapeError(
            f"mse shape mismatch: preds {preds.shape} vs targets {targets.shape}."
        )
    if preds.size == 0:
        return float("nan")
    return float(np.mean((preds._data - targets._data) ** 2))


def mae(preds: Tensor, targets: Tensor) -> float:
    """Compute mean absolute error."""
    if preds.shape != targets.shape:
        raise ShapeError(
            f"mae shape mismatch: preds {preds.shape} vs targets {targets.shape}."
        )
    if preds.size == 0:
        return float("nan")
    return float(np.mean(np.abs(preds._data - targets._data)))


def rmse(preds: Tensor, targets: Tensor) -> float:
    """Compute root mean squared error."""
    if preds.shape != targets.shape:
        raise ShapeError(
            f"rmse shape mismatch: preds {preds.shape} vs targets {targets.shape}."
        )
    if preds.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((preds._data - targets._data) ** 2)))


def r2_score(preds: Tensor, targets: Tensor) -> float:
    """Compute coefficient of determination (R^2)."""
    if preds.shape != targets.shape:
        raise ShapeError(
            f"r2_score shape mismatch: preds {preds.shape} vs targets {targets.shape}."
        )
    if preds.size == 0:
        return float("nan")
    y = targets._data.astype(np.float64)
    y_hat = preds._data.astype(np.float64)
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else float("nan")
    return 1.0 - ss_res / ss_tot
