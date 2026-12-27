"""2-D pooling layers (MaxPool2d, AvgPool2d, AdaptiveAvgPool2d) with autograd."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from tensorix.autograd.mode import is_grad_enabled
from tensorix.autograd.node import BackwardFn, Node
from tensorix.core.tensor import Tensor
from tensorix.exceptions import ConfigurationError, DTypeError, ShapeError
from tensorix.nn.conv import _conv2d_out_size, _pair
from tensorix.nn.module import Module

__all__ = [
    "AdaptiveAvgPool2d",
    "AvgPool2d",
    "MaxPool2d",
    "adaptive_avg_pool2d",
    "avg_pool2d",
    "max_pool2d",
]

type NDArray = np.ndarray[Any, Any]


def _attach_pool(
    out_arr: NDArray,
    op_name: str,
    x: Tensor,
    saved: tuple[Any, ...],
    backward_fn: BackwardFn,
) -> Tensor:
    if is_grad_enabled() and x.requires_grad:
        node = Node(op_name, (x,), saved, backward_fn)
        out = Tensor._from_validated_ndarray(
            out_arr, device=x.device, requires_grad=True, grad_fn=node
        )
        node.output_id = id(out)
        return out
    return Tensor._from_validated_ndarray(out_arr, device=x.device)


def _validate_pool_input(x: Tensor, name: str) -> None:
    if not np.issubdtype(x.dtype, np.floating):
        raise DTypeError(f"{name} requires floating-point input, got {x.dtype.name!r}.")
    if x.ndim != 4:
        raise ShapeError(f"{name} expects 4-D NCHW input, got shape {x.shape}.")


# ----------------------------------------------------------------------
# MaxPool2d (deterministic first-occurrence row-major tie-breaking)
# ----------------------------------------------------------------------
def _max_pool2d_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    in_shape, argmax_idx, k_h, k_w, s_h, s_w, p_h, p_w = saved
    n, c, h_in, w_in = in_shape
    h_pad, w_pad = h_in + 2 * p_h, w_in + 2 * p_w
    _, _, h_out, w_out = grad_out.shape

    dx_pad = np.zeros((n, c, h_pad, w_pad), dtype=grad_out.dtype)
    for kh in range(k_h):
        h_end = kh + s_h * h_out
        for kw in range(k_w):
            w_end = kw + s_w * w_out
            flat_k = kh * k_w + kw
            mask = argmax_idx == flat_k
            dx_pad[:, :, kh:h_end:s_h, kw:w_end:s_w] += grad_out * mask

    if p_h == 0 and p_w == 0:
        return (dx_pad,)
    h_slice_end = h_pad - p_h if p_h > 0 else h_pad
    w_slice_end = w_pad - p_w if p_w > 0 else w_pad
    return (dx_pad[:, :, p_h:h_slice_end, p_w:w_slice_end].copy(),)


def max_pool2d(
    x: Tensor,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
) -> Tensor:
    """Apply 2-D max pooling with deterministic row-major first-index tie-breaking."""
    _validate_pool_input(x, "max_pool2d")
    k_h, k_w = _pair(kernel_size, "kernel_size", min_value=1)
    s_h, s_w = (k_h, k_w) if stride is None else _pair(stride, "stride", min_value=1)
    p_h, p_w = _pair(padding, "padding", min_value=0)
    if p_h > k_h // 2 or p_w > k_w // 2:
        raise ConfigurationError(
            f"max_pool2d padding ({p_h}, {p_w}) must be at most half kernel size "
            f"({k_h // 2}, {k_w // 2})."
        )
    _, _, h_in, w_in = x.shape
    _conv2d_out_size(h_in, w_in, k_h, k_w, s_h, s_w, p_h, p_w)

    if p_h > 0 or p_w > 0:
        x_pad = np.pad(
            x._data,
            ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)),
            mode="constant",
            constant_values=-np.inf,
        )
    else:
        x_pad = x._data

    windows = sliding_window_view(x_pad, window_shape=(k_h, k_w), axis=(2, 3))
    strided = windows[:, :, ::s_h, ::s_w, :, :]  # (N, C, H_out, W_out, K_h, K_w)
    flat_win = strided.reshape(*strided.shape[:4], k_h * k_w)
    argmax_idx = np.argmax(flat_win, axis=-1)
    out_arr = np.asarray(np.max(flat_win, axis=-1), dtype=x.dtype)
    return _attach_pool(
        out_arr,
        "max_pool2d",
        x,
        (x.shape, argmax_idx, k_h, k_w, s_h, s_w, p_h, p_w),
        _max_pool2d_backward,
    )


# ----------------------------------------------------------------------
# AvgPool2d (count_include_pad=True semantics)
# ----------------------------------------------------------------------
def _avg_pool2d_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    in_shape, k_h, k_w, s_h, s_w, p_h, p_w = saved
    n, c, h_in, w_in = in_shape
    h_pad, w_pad = h_in + 2 * p_h, w_in + 2 * p_w
    _, _, h_out, w_out = grad_out.shape

    scale = grad_out / float(k_h * k_w)
    dx_pad = np.zeros((n, c, h_pad, w_pad), dtype=grad_out.dtype)
    for kh in range(k_h):
        h_end = kh + s_h * h_out
        for kw in range(k_w):
            w_end = kw + s_w * w_out
            dx_pad[:, :, kh:h_end:s_h, kw:w_end:s_w] += scale

    if p_h == 0 and p_w == 0:
        return (dx_pad,)
    h_slice_end = h_pad - p_h if p_h > 0 else h_pad
    w_slice_end = w_pad - p_w if p_w > 0 else w_pad
    return (dx_pad[:, :, p_h:h_slice_end, p_w:w_slice_end].copy(),)


def avg_pool2d(
    x: Tensor,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
) -> Tensor:
    """Apply 2-D average pooling (``count_include_pad=True`` semantics)."""
    _validate_pool_input(x, "avg_pool2d")
    k_h, k_w = _pair(kernel_size, "kernel_size", min_value=1)
    s_h, s_w = (k_h, k_w) if stride is None else _pair(stride, "stride", min_value=1)
    p_h, p_w = _pair(padding, "padding", min_value=0)
    if p_h > k_h // 2 or p_w > k_w // 2:
        raise ConfigurationError(
            f"avg_pool2d padding ({p_h}, {p_w}) must be at most half kernel size "
            f"({k_h // 2}, {k_w // 2})."
        )
    _, _, h_in, w_in = x.shape
    _conv2d_out_size(h_in, w_in, k_h, k_w, s_h, s_w, p_h, p_w)

    if p_h > 0 or p_w > 0:
        x_pad = np.pad(
            x._data, ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)), mode="constant"
        )
    else:
        x_pad = x._data

    windows = sliding_window_view(x_pad, window_shape=(k_h, k_w), axis=(2, 3))
    strided = windows[:, :, ::s_h, ::s_w, :, :]
    out_arr = np.asarray(np.mean(strided, axis=(-2, -1)), dtype=x.dtype)
    return _attach_pool(
        out_arr,
        "avg_pool2d",
        x,
        (x.shape, k_h, k_w, s_h, s_w, p_h, p_w),
        _avg_pool2d_backward,
    )


# ----------------------------------------------------------------------
# AdaptiveAvgPool2d
# ----------------------------------------------------------------------
def _adaptive_avg_pool2d_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    in_shape, o_h, o_w = saved
    _, _, h_in, w_in = in_shape
    dx = np.zeros(in_shape, dtype=grad_out.dtype)
    for ih in range(o_h):
        h0 = math.floor(ih * h_in / o_h)
        h1 = math.ceil((ih + 1) * h_in / o_h)
        for iw in range(o_w):
            w0 = math.floor(iw * w_in / o_w)
            w1 = math.ceil((iw + 1) * w_in / o_w)
            area = float((h1 - h0) * (w1 - w0))
            dx[:, :, h0:h1, w0:w1] += grad_out[:, :, ih : ih + 1, iw : iw + 1] / area
    return (dx,)


def adaptive_avg_pool2d(
    x: Tensor,
    output_size: int | tuple[int, int],
) -> Tensor:
    """Apply adaptive 2-D average pooling to produce spatial size ``output_size``."""
    _validate_pool_input(x, "adaptive_avg_pool2d")
    o_h, o_w = _pair(output_size, "output_size", min_value=1)
    n, c, h_in, w_in = x.shape
    out_arr = np.empty((n, c, o_h, o_w), dtype=x.dtype)
    for ih in range(o_h):
        h0 = math.floor(ih * h_in / o_h)
        h1 = math.ceil((ih + 1) * h_in / o_h)
        for iw in range(o_w):
            w0 = math.floor(iw * w_in / o_w)
            w1 = math.ceil((iw + 1) * w_in / o_w)
            out_arr[:, :, ih, iw] = np.mean(x._data[:, :, h0:h1, w0:w1], axis=(2, 3))
    return _attach_pool(
        out_arr,
        "adaptive_avg_pool2d",
        x,
        (x.shape, o_h, o_w),
        _adaptive_avg_pool2d_backward,
    )


# ----------------------------------------------------------------------
# Module Wrappers
# ----------------------------------------------------------------------
class MaxPool2d(Module):
    """2-D max pooling layer."""

    kernel_size: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int]

    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
    ) -> None:
        super().__init__()
        self.kernel_size = _pair(kernel_size, "kernel_size", min_value=1)
        self.stride = (
            self.kernel_size if stride is None else _pair(stride, "stride", min_value=1)
        )
        self.padding = _pair(padding, "padding", min_value=0)

    def forward(self, x: Tensor) -> Tensor:
        return max_pool2d(x, self.kernel_size, stride=self.stride, padding=self.padding)

    def extra_repr(self) -> str:
        return (
            f"kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}"
        )


class AvgPool2d(Module):
    """2-D average pooling layer (``count_include_pad=True``)."""

    kernel_size: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int]

    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
    ) -> None:
        super().__init__()
        self.kernel_size = _pair(kernel_size, "kernel_size", min_value=1)
        self.stride = (
            self.kernel_size if stride is None else _pair(stride, "stride", min_value=1)
        )
        self.padding = _pair(padding, "padding", min_value=0)

    def forward(self, x: Tensor) -> Tensor:
        return avg_pool2d(x, self.kernel_size, stride=self.stride, padding=self.padding)

    def extra_repr(self) -> str:
        return (
            f"kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}"
        )


class AdaptiveAvgPool2d(Module):
    """Adaptive 2-D average pooling layer."""

    output_size: tuple[int, int]

    def __init__(self, output_size: int | tuple[int, int]) -> None:
        super().__init__()
        self.output_size = _pair(output_size, "output_size", min_value=1)

    def forward(self, x: Tensor) -> Tensor:
        return adaptive_avg_pool2d(x, self.output_size)

    def extra_repr(self) -> str:
        return f"output_size={self.output_size}"
