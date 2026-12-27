"""Vectorized NCHW Conv2d with bounded-memory im2col/col2im and autograd."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from tensorix.autograd.mode import is_grad_enabled
from tensorix.autograd.node import Node
from tensorix.config import get_config
from tensorix.core.tensor import Tensor
from tensorix.dtypes import DTypeLike, resolve_dtype
from tensorix.exceptions import ConfigurationError, DTypeError, ShapeError
from tensorix.nn import init
from tensorix.nn.module import Module
from tensorix.nn.parameter import Parameter

__all__ = ["DEFAULT_CONV_MEMORY_BUDGET_BYTES", "Conv2d", "conv2d"]

type NDArray = np.ndarray[Any, Any]

# Cap temporary im2col buffer per batch chunk to avoid unbounded allocations.
DEFAULT_CONV_MEMORY_BUDGET_BYTES = 64 * 1024 * 1024  # 64 MiB


def _pair(
    value: int | tuple[int, int], name: str, *, min_value: int
) -> tuple[int, int]:
    if isinstance(value, bool):
        raise ConfigurationError(
            f"{name} must be an int or pair of ints, got {value!r}."
        )
    pair = (value, value) if isinstance(value, int) else value
    if len(pair) != 2:
        raise ConfigurationError(f"{name} must have length 2, got {pair!r}.")
    for item in pair:
        if isinstance(item, bool) or not isinstance(item, int) or item < min_value:
            raise ConfigurationError(
                f"{name} values must be integers >= {min_value}, got {value!r}."
            )
    return (pair[0], pair[1])


def _conv2d_out_size(
    h_in: int,
    w_in: int,
    k_h: int,
    k_w: int,
    s_h: int,
    s_w: int,
    p_h: int,
    p_w: int,
) -> tuple[int, int]:
    h_out = (h_in + 2 * p_h - k_h) // s_h + 1
    w_out = (w_in + 2 * p_w - k_w) // s_w + 1
    if h_out < 1 or w_out < 1:
        raise ShapeError(
            f"Invalid Conv2d output spatial size ({h_out}, {w_out}) for input "
            f"({h_in}, {w_in}), kernel=({k_h}, {k_w}), stride=({s_h}, {s_w}), "
            f"padding=({p_h}, {p_w})."
        )
    return h_out, w_out


def _im2col(
    x_pad: NDArray,
    k_h: int,
    k_w: int,
    s_h: int,
    s_w: int,
) -> NDArray:
    """Extract patches from padded NCHW array into shape (N, C*K_h*K_w, H_out*W_out)."""
    windows = sliding_window_view(x_pad, window_shape=(k_h, k_w), axis=(2, 3))
    strided = windows[:, :, ::s_h, ::s_w, :, :]  # (N, C, H_out, W_out, K_h, K_w)
    n, c, h_out, w_out, _, _ = strided.shape
    return np.ascontiguousarray(
        strided.transpose(0, 1, 4, 5, 2, 3).reshape(n, c * k_h * k_w, h_out * w_out)
    )


def _col2im(
    cols: NDArray,
    n: int,
    c: int,
    h_in: int,
    w_in: int,
    k_h: int,
    k_w: int,
    s_h: int,
    s_w: int,
    p_h: int,
    p_w: int,
    h_out: int,
    w_out: int,
) -> NDArray:
    """Accumulate column gradients back into NCHW input with overlapping windows."""
    h_pad = h_in + 2 * p_h
    w_pad = w_in + 2 * p_w
    dx_pad = np.zeros((n, c, h_pad, w_pad), dtype=cols.dtype)
    cols_6d = cols.reshape(n, c, k_h, k_w, h_out, w_out)
    for kh in range(k_h):
        h_end = kh + s_h * h_out
        for kw in range(k_w):
            w_end = kw + s_w * w_out
            dx_pad[:, :, kh:h_end:s_h, kw:w_end:s_w] += cols_6d[:, :, kh, kw, :, :]
    if p_h == 0 and p_w == 0:
        return dx_pad
    h_slice_end = h_pad - p_h if p_h > 0 else h_pad
    w_slice_end = w_pad - p_w if p_w > 0 else w_pad
    return dx_pad[:, :, p_h:h_slice_end, p_w:w_slice_end].copy()


def _chunk_size(
    n: int,
    c_in: int,
    k_h: int,
    k_w: int,
    h_out: int,
    w_out: int,
    itemsize: int,
    budget_bytes: int,
) -> int:
    per_sample = max(1, c_in * k_h * k_w * h_out * w_out * itemsize)
    return max(1, min(n, budget_bytes // per_sample))


def _conv2d_backward(
    grad_out: NDArray,
    saved: tuple[Any, ...],
) -> tuple[NDArray | None, ...]:
    (
        x_arr,
        w_arr,
        stride,
        padding,
        x_req,
        w_req,
        b_req,
        has_bias,
        budget_bytes,
    ) = saved
    s_h, s_w = stride
    p_h, p_w = padding
    n, c_in, h_in, w_in = x_arr.shape
    c_out, _, k_h, k_w = w_arr.shape
    _, _, h_out, w_out = grad_out.shape

    w_2d = w_arr.reshape(c_out, c_in * k_h * k_w)
    dx = np.zeros_like(x_arr) if x_req else None
    dw = np.zeros_like(w_arr) if w_req else None
    db = (
        np.sum(grad_out, axis=(0, 2, 3)).astype(w_arr.dtype, copy=False)
        if b_req
        else None
    )

    if x_req or w_req:
        step = _chunk_size(
            n, c_in, k_h, k_w, h_out, w_out, x_arr.itemsize, budget_bytes
        )
        for start in range(0, n, step):
            end = min(n, start + step)
            chunk_n = end - start
            x_chunk = x_arr[start:end]
            g_chunk = grad_out[start:end].reshape(chunk_n, c_out, h_out * w_out)

            if w_req and dw is not None:
                if p_h > 0 or p_w > 0:
                    x_pad = np.pad(
                        x_chunk,
                        ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)),
                        mode="constant",
                    )
                else:
                    x_pad = x_chunk
                cols = _im2col(x_pad, k_h, k_w, s_h, s_w)
                # (chunk_n, C_out, L) @ (chunk_n, L, K) -> sum over batch
                dw_chunk = np.matmul(g_chunk, np.swapaxes(cols, 1, 2)).sum(axis=0)
                dw += dw_chunk.reshape(c_out, c_in, k_h, k_w)

            if x_req and dx is not None:
                # (C_out, K)^T @ (chunk_n, C_out, L) -> (chunk_n, K, L)
                dcols = np.matmul(w_2d.T, g_chunk)
                dx[start:end] = _col2im(
                    dcols,
                    chunk_n,
                    c_in,
                    h_in,
                    w_in,
                    k_h,
                    k_w,
                    s_h,
                    s_w,
                    p_h,
                    p_w,
                    h_out,
                    w_out,
                )

    if has_bias:
        return (dx, dw, db)
    return (dx, dw)


def conv2d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    groups: int = 1,
    dilation: int | tuple[int, int] = 1,
    *,
    memory_budget_bytes: int = DEFAULT_CONV_MEMORY_BUDGET_BYTES,
) -> Tensor:
    """Apply 2-D convolution over an NCHW floating-point tensor."""
    if groups != 1:
        raise ConfigurationError(
            f"Grouped convolution (groups={groups}) is not supported in Phase 07."
        )
    d_h, d_w = _pair(dilation, "dilation", min_value=1)
    if d_h != 1 or d_w != 1:
        raise ConfigurationError(
            f"Dilated convolution (dilation={dilation}) is not supported in Phase 07."
        )
    if not np.issubdtype(x.dtype, np.floating) or not np.issubdtype(
        weight.dtype, np.floating
    ):
        raise DTypeError(
            f"conv2d requires floating-point tensors, got {x.dtype.name!r} "
            f"and {weight.dtype.name!r}."
        )
    if x.ndim != 4:
        raise ShapeError(f"conv2d expects 4-D NCHW input, got shape {x.shape}.")
    if weight.ndim != 4:
        raise ShapeError(
            f"conv2d expects 4-D (C_out, C_in, K_h, K_w) weight, got {weight.shape}."
        )
    n, c_in, h_in, w_in = x.shape
    c_out, w_cin, k_h, k_w = weight.shape
    if c_in != w_cin:
        raise ShapeError(
            f"conv2d channel mismatch: input has {c_in} channels, "
            f"weight expects {w_cin}."
        )
    if bias is not None:
        if not np.issubdtype(bias.dtype, np.floating):
            raise DTypeError(
                f"conv2d bias must be floating-point, got {bias.dtype.name!r}."
            )
        if bias.shape != (c_out,):
            raise ShapeError(
                f"conv2d bias shape mismatch: expected ({c_out},), got {bias.shape}."
            )

    s_h, s_w = _pair(stride, "stride", min_value=1)
    p_h, p_w = _pair(padding, "padding", min_value=0)
    h_out, w_out = _conv2d_out_size(h_in, w_in, k_h, k_w, s_h, s_w, p_h, p_w)

    out_dtype = np.result_type(x.dtype, weight.dtype)
    if bias is not None:
        out_dtype = np.result_type(out_dtype, bias.dtype)
    x_arr = x._data.astype(out_dtype, copy=False)
    w_arr = weight._data.astype(out_dtype, copy=False)
    w_2d = w_arr.reshape(c_out, c_in * k_h * k_w)

    out_arr = np.empty((n, c_out, h_out, w_out), dtype=out_dtype)
    step = _chunk_size(
        n, c_in, k_h, k_w, h_out, w_out, x_arr.itemsize, memory_budget_bytes
    )
    for start in range(0, n, step):
        end = min(n, start + step)
        x_chunk = x_arr[start:end]
        if p_h > 0 or p_w > 0:
            x_pad = np.pad(
                x_chunk, ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)), mode="constant"
            )
        else:
            x_pad = x_chunk
        cols = _im2col(x_pad, k_h, k_w, s_h, s_w)
        # (C_out, K) @ (chunk_n, K, L) -> (chunk_n, C_out, L)
        out_chunk = np.matmul(w_2d, cols)
        out_arr[start:end] = out_chunk.reshape(end - start, c_out, h_out, w_out)

    if bias is not None:
        out_arr += bias._data.astype(out_dtype, copy=False).reshape(1, c_out, 1, 1)

    inputs: tuple[Tensor, ...] = (x, weight) if bias is None else (x, weight, bias)
    needs_grad = is_grad_enabled() and any(t.requires_grad for t in inputs)
    if needs_grad:
        saved = (
            x_arr,
            w_arr,
            (s_h, s_w),
            (p_h, p_w),
            x.requires_grad,
            weight.requires_grad,
            bias.requires_grad if bias is not None else False,
            bias is not None,
            memory_budget_bytes,
        )
        node = Node("conv2d", inputs, saved, _conv2d_backward)
        out = Tensor._from_validated_ndarray(
            out_arr, device=x.device, requires_grad=True, grad_fn=node
        )
        node.output_id = id(out)
        return out
    return Tensor._from_validated_ndarray(out_arr, device=x.device)


class Conv2d(Module):
    """2-D convolutional layer operating on NCHW tensors."""

    in_channels: int
    out_channels: int
    kernel_size: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int]
    weight: Parameter
    bias: Parameter | None

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        bias: bool = True,
        groups: int = 1,
        dilation: int | tuple[int, int] = 1,
        *,
        dtype: DTypeLike | None = None,
        generator: np.random.Generator | None = None,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ConfigurationError(
                "in_channels and out_channels must be positive integers."
            )
        if groups != 1:
            raise ConfigurationError(
                f"Grouped convolution (groups={groups}) is not supported in Phase 07."
            )
        d_h, d_w = _pair(dilation, "dilation", min_value=1)
        if d_h != 1 or d_w != 1:
            raise ConfigurationError(
                f"Dilated convolution (dilation={dilation}) is unsupported in Phase 07."
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size, "kernel_size", min_value=1)
        self.stride = _pair(stride, "stride", min_value=1)
        self.padding = _pair(padding, "padding", min_value=0)

        resolved_dtype = (
            resolve_dtype(dtype)
            if dtype is not None
            else get_config().default_float_dtype
        )
        k_h, k_w = self.kernel_size
        self.weight = Parameter(
            np.empty((out_channels, in_channels, k_h, k_w), dtype=resolved_dtype),
            dtype=resolved_dtype,
        )
        init.kaiming_uniform_(self.weight, a=math.sqrt(5.0), generator=generator)

        if bias:
            fan_in = in_channels * k_h * k_w
            bound = 1.0 / math.sqrt(fan_in)
            self.bias = Parameter(
                np.empty((out_channels,), dtype=resolved_dtype),
                dtype=resolved_dtype,
            )
            init.uniform_(self.bias, -bound, bound, generator=generator)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: Tensor) -> Tensor:
        return conv2d(
            x,
            self.weight,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
        )

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}, bias={self.bias is not None}"
        )
