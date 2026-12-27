"""Image layout, normalization, and safe CNN inspection utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from tensorix.autograd.mode import no_grad
from tensorix.core.tensor import Tensor
from tensorix.dtypes import FLOAT32, DTypeLike, resolve_dtype
from tensorix.exceptions import ShapeError
from tensorix.nn.containers import Sequential
from tensorix.nn.conv import Conv2d

__all__ = [
    "capture_feature_maps",
    "inspect_kernels",
    "normalize_images",
    "to_nchw",
]


def to_nchw(
    images: Tensor | np.ndarray[Any, Any],
    *,
    layout: str = "NHWC",
    dtype: DTypeLike = FLOAT32,
) -> Tensor:
    """Convert image array/tensor into canonical NCHW floating-point ``Tensor``."""
    arr = images.numpy() if isinstance(images, Tensor) else np.asarray(images)
    target_dtype = resolve_dtype(dtype)
    if arr.ndim == 2:
        nchw = arr[np.newaxis, np.newaxis, :, :]
    elif arr.ndim == 3:
        nchw = arr[:, np.newaxis, :, :]
    elif arr.ndim == 4:
        key = layout.upper()
        if key == "NCHW":
            nchw = arr
        elif key == "NHWC":
            nchw = np.transpose(arr, (0, 3, 1, 2))
        else:
            raise ShapeError(f"Unsupported layout {layout!r}; expected NHWC or NCHW.")
    else:
        raise ShapeError(f"to_nchw expects 2-D, 3-D, or 4-D images, got {arr.shape}.")
    return Tensor._from_validated_ndarray(
        np.ascontiguousarray(nchw, dtype=target_dtype)
    )


def normalize_images(
    images: Tensor,
    mean: Sequence[float],
    std: Sequence[float],
    *,
    eps: float = 1e-8,
) -> Tensor:
    """Normalize an NCHW image tensor channel-wise using ``(x - mean) / std``."""
    if images.ndim != 4:
        raise ShapeError(
            f"normalize_images expects 4-D NCHW tensor, got {images.shape}."
        )
    channels = images.shape[1]
    if len(mean) != channels or len(std) != channels:
        raise ShapeError(
            f"mean/std length must match channels ({channels}), "
            f"got {len(mean)} and {len(std)}."
        )
    mean_arr = np.asarray(mean, dtype=images.dtype).reshape(1, channels, 1, 1)
    std_arr = np.asarray(std, dtype=images.dtype).reshape(1, channels, 1, 1)
    safe_std = np.where(np.abs(std_arr) < eps, 1.0, std_arr)
    return Tensor._from_validated_ndarray((images._data - mean_arr) / safe_std)


def inspect_kernels(layer: Conv2d) -> dict[str, Any]:
    """Return a read-safe summary and defensive copy of a ``Conv2d`` kernel tensor."""
    w = layer.weight.numpy(copy=True)
    return {
        "shape": w.shape,
        "dtype": w.dtype.name,
        "min": float(np.min(w)),
        "max": float(np.max(w)),
        "mean": float(np.mean(w)),
        "std": float(np.std(w)),
        "data": w,
    }


def capture_feature_maps(
    model: Sequential,
    x: Tensor,
    *,
    max_samples: int = 1,
) -> list[dict[str, Any]]:
    """Run ``eval()`` + ``no_grad()`` through a ``Sequential`` and copy activations."""
    prev_training = model.training
    captured: list[dict[str, Any]] = []
    try:
        model.eval()
        with no_grad():
            cur = x[:max_samples]
            for name, layer in model.named_children():
                cur = layer(cur)
                captured.append(
                    {
                        "layer": f"{name}:{type(layer).__name__}",
                        "shape": cur.shape,
                        "dtype": cur.dtype.name,
                        "data": cur.numpy(copy=True),
                    }
                )
    finally:
        model.train(prev_training)
    return captured
