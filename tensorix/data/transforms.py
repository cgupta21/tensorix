"""Leak-free preprocessing transforms and one-hot encoding for TENSORIX."""

from __future__ import annotations

from typing import Any

import numpy as np

from tensorix.core.tensor import Tensor
from tensorix.dtypes import FLOAT32, DTypeLike, resolve_dtype
from tensorix.exceptions import ConfigurationError, DTypeError, ShapeError

__all__ = ["Normalizer", "StandardScaler", "one_hot"]


class Normalizer:
    """Min-max normalizer fitted strictly on training data to avoid leakage."""

    min_: np.ndarray[Any, Any] | None
    max_: np.ndarray[Any, Any] | None
    eps: float

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = float(eps)
        self.min_ = None
        self.max_ = None

    def fit(self, x_train: Tensor) -> Normalizer:
        """Compute per-feature min and max from training data only."""
        if not np.issubdtype(x_train.dtype, np.floating):
            raise DTypeError(
                f"Normalizer expects floating-point input, got {x_train.dtype.name!r}."
            )
        self.min_ = np.min(x_train._data, axis=0, keepdims=True).copy()
        self.max_ = np.max(x_train._data, axis=0, keepdims=True).copy()
        return self

    def transform(self, x: Tensor) -> Tensor:
        """Scale ``x`` to ``[0, 1]`` using previously fitted training statistics."""
        if self.min_ is None or self.max_ is None:
            raise ConfigurationError(
                "Normalizer must be fitted on training data first."
            )
        span = np.where((self.max_ - self.min_) < self.eps, 1.0, self.max_ - self.min_)
        scaled = (x._data - self.min_) / span
        return Tensor._from_validated_ndarray(
            np.asarray(scaled, dtype=x.dtype),
            device=x.device,
        )

    def fit_transform(self, x_train: Tensor) -> Tensor:
        """Fit on training data and return normalized training tensor."""
        return self.fit(x_train).transform(x_train)


class StandardScaler:
    """Zero-mean, unit-variance scaler fitted strictly on training data."""

    mean_: np.ndarray[Any, Any] | None
    std_: np.ndarray[Any, Any] | None
    eps: float

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = float(eps)
        self.mean_ = None
        self.std_ = None

    def fit(self, x_train: Tensor) -> StandardScaler:
        """Compute per-feature mean and std from training data only."""
        if not np.issubdtype(x_train.dtype, np.floating):
            raise DTypeError(
                f"StandardScaler expects floating-point input, "
                f"got {x_train.dtype.name!r}."
            )
        self.mean_ = np.mean(x_train._data, axis=0, keepdims=True).copy()
        self.std_ = np.std(x_train._data, axis=0, keepdims=True).copy()
        return self

    def transform(self, x: Tensor) -> Tensor:
        """Standardize ``x`` using previously fitted training statistics."""
        if self.mean_ is None or self.std_ is None:
            raise ConfigurationError(
                "StandardScaler must be fitted on training data first."
            )
        denom = np.where(self.std_ < self.eps, 1.0, self.std_)
        scaled = (x._data - self.mean_) / denom
        return Tensor._from_validated_ndarray(
            np.asarray(scaled, dtype=x.dtype),
            device=x.device,
        )

    def fit_transform(self, x_train: Tensor) -> Tensor:
        """Fit on training data and return standardized training tensor."""
        return self.fit(x_train).transform(x_train)


def one_hot(
    indices: Tensor,
    num_classes: int,
    *,
    dtype: DTypeLike = FLOAT32,
) -> Tensor:
    """Encode integer class indices into one-hot vectors along a new last axis."""
    if not np.issubdtype(indices.dtype, np.integer):
        raise DTypeError(
            f"one_hot requires integer indices, got {indices.dtype.name!r}."
        )
    if num_classes <= 0:
        raise ConfigurationError(f"num_classes must be positive, got {num_classes}.")
    arr = indices._data
    if arr.size > 0 and (int(np.min(arr)) < 0 or int(np.max(arr)) >= num_classes):
        raise ShapeError(f"one_hot indices must be in [0, {num_classes - 1}].")
    target_dtype = resolve_dtype(dtype)
    eye = np.eye(num_classes, dtype=target_dtype)
    return Tensor._from_validated_ndarray(eye[arr].copy(), device=indices.device)
