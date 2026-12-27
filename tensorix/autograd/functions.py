"""Backward VJP formulas for differentiable TENSORIX operations."""

from __future__ import annotations

from typing import Any

import numpy as np

from tensorix.autograd.node import unbroadcast

__all__ = [
    "abs_backward",
    "add_backward",
    "astype_backward",
    "concatenate_backward",
    "cos_backward",
    "dot_backward",
    "exp_backward",
    "getitem_backward",
    "log_backward",
    "matmul_backward",
    "max_backward",
    "mean_backward",
    "min_backward",
    "mul_backward",
    "neg_backward",
    "pow_backward",
    "reshape_backward",
    "sin_backward",
    "split_backward",
    "sqrt_backward",
    "stack_backward",
    "std_backward",
    "sub_backward",
    "sum_backward",
    "tanh_backward",
    "transpose_backward",
    "true_div_backward",
    "var_backward",
]

type NDArray = np.ndarray[Any, Any]
type GradTuple = tuple[NDArray | None, ...]


def _expand_reduced(
    arr: NDArray,
    input_shape: tuple[int, ...],
    axis: int | tuple[int, ...] | None,
    keepdims: bool,
) -> NDArray:
    if keepdims:
        return np.broadcast_to(arr, input_shape)
    if axis is None:
        return np.broadcast_to(arr, input_shape)
    axes = (axis,) if isinstance(axis, int) else axis
    target = list(arr.shape)
    for ax in sorted(axes):
        target.insert(ax, 1)
    return np.broadcast_to(np.reshape(arr, tuple(target)), input_shape)


def add_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    a_shape, b_shape, a_req, b_req = saved
    ga = unbroadcast(grad_out, a_shape) if a_req else None
    gb = unbroadcast(grad_out, b_shape) if b_req else None
    return (ga, gb)


def sub_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    a_shape, b_shape, a_req, b_req = saved
    ga = unbroadcast(grad_out, a_shape) if a_req else None
    gb = unbroadcast(-grad_out, b_shape) if b_req else None
    return (ga, gb)


def mul_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    a, b, a_shape, b_shape, a_req, b_req = saved
    ga = unbroadcast(grad_out * b, a_shape) if a_req else None
    gb = unbroadcast(grad_out * a, b_shape) if b_req else None
    return (ga, gb)


def true_div_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    a, b, a_shape, b_shape, a_req, b_req = saved
    ga = unbroadcast(grad_out / b, a_shape) if a_req else None
    gb = unbroadcast(-grad_out * a / (b * b), b_shape) if b_req else None
    return (ga, gb)


def pow_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    a, b, out, a_shape, b_shape, a_req, b_req = saved
    ga = unbroadcast(grad_out * b * np.power(a, b - 1), a_shape) if a_req else None
    gb = unbroadcast(grad_out * out * np.log(a), b_shape) if b_req else None
    return (ga, gb)


def neg_backward(grad_out: NDArray, _saved: tuple[Any, ...]) -> GradTuple:
    return (-grad_out,)


def abs_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    (a,) = saved
    # Subgradient convention: 0 at a == 0, matching np.sign(0) == 0.
    return (grad_out * np.sign(a),)


def matmul_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    a, b, a_req, b_req = saved
    a_ndim = a.ndim
    b_ndim = b.ndim

    if a_ndim == 1 and b_ndim == 1:
        ga = grad_out * b if a_req else None
        gb = grad_out * a if b_req else None
        return (ga, gb)

    a_prom = a[np.newaxis, :] if a_ndim == 1 else a
    b_prom = b[..., np.newaxis] if b_ndim == 1 else b
    g_prom = grad_out
    if a_ndim == 1:
        g_prom = np.expand_dims(g_prom, axis=-2)
    if b_ndim == 1:
        g_prom = np.expand_dims(g_prom, axis=-1)

    ga_out: NDArray | None = None
    gb_out: NDArray | None = None
    if a_req:
        ga_prom = np.matmul(g_prom, np.swapaxes(b_prom, -1, -2))
        ga_unb = unbroadcast(ga_prom, a_prom.shape)
        ga_out = np.squeeze(ga_unb, axis=0) if a_ndim == 1 else ga_unb
    if b_req:
        gb_prom = np.matmul(np.swapaxes(a_prom, -1, -2), g_prom)
        gb_unb = unbroadcast(gb_prom, b_prom.shape)
        gb_out = np.squeeze(gb_unb, axis=-1) if b_ndim == 1 else gb_unb
    return (ga_out, gb_out)


def dot_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    a, b, a_req, b_req = saved
    if a.ndim == 0 or b.ndim == 0:
        ga = unbroadcast(grad_out * b, a.shape) if a_req else None
        gb = unbroadcast(grad_out * a, b.shape) if b_req else None
        return (ga, gb)
    if a.ndim == 1 and b.ndim == 1:
        ga = grad_out * b if a_req else None
        gb = grad_out * a if b_req else None
        return (ga, gb)
    if a.ndim == 2 and b.ndim == 2:
        ga = np.matmul(grad_out, b.T) if a_req else None
        gb = np.matmul(a.T, grad_out) if b_req else None
        return (ga, gb)
    if a.ndim == 2 and b.ndim == 1:
        ga = np.outer(grad_out, b) if a_req else None
        gb = np.matmul(a.T, grad_out) if b_req else None
        return (ga, gb)
    if a.ndim == 1 and b.ndim == 2:
        ga = np.matmul(b, grad_out) if a_req else None
        gb = np.outer(a, grad_out) if b_req else None
        return (ga, gb)

    # General N-D NumPy dot: contracts last axis of a with second-to-last axis of b.
    b_contract_axis = b.ndim - 2
    g_a_axes = tuple(range(a.ndim - 1, grad_out.ndim))
    b_axes = tuple(i for i in range(b.ndim) if i != b_contract_axis)
    g_b_axes = tuple(range(a.ndim - 1))
    a_axes = tuple(range(a.ndim - 1))

    ga = None
    if a_req:
        ga = np.tensordot(grad_out, b, axes=(g_a_axes, b_axes))
    gb = None
    if b_req:
        gb_raw = np.tensordot(a, grad_out, axes=(a_axes, g_b_axes))
        # Move contracted axis (now at position 0) back to b_contract_axis.
        gb = np.moveaxis(gb_raw, 0, b_contract_axis)
    return (ga, gb)


def exp_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    (out,) = saved
    return (grad_out * out,)


def log_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    (a,) = saved
    return (grad_out / a,)


def sqrt_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    (out,) = saved
    return (grad_out / (2.0 * out),)


def sin_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    (a,) = saved
    return (grad_out * np.cos(a),)


def cos_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    (a,) = saved
    return (-grad_out * np.sin(a),)


def tanh_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    (out,) = saved
    return (grad_out * (1.0 - out * out),)


def sum_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    input_shape, axis, keepdims = saved
    return (_expand_reduced(grad_out, input_shape, axis, keepdims).copy(),)


def mean_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    input_shape, axis, keepdims, count = saved
    scaled = grad_out / count
    return (_expand_reduced(scaled, input_shape, axis, keepdims).copy(),)


def _extrema_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    """Tie-breaking convention: split gradient equally across tied extrema."""
    a, out, axis, keepdims = saved
    out_exp = _expand_reduced(out, a.shape, axis, keepdims)
    grad_exp = _expand_reduced(grad_out, a.shape, axis, keepdims)
    mask = (a == out_exp).astype(grad_out.dtype)
    counts = np.sum(mask, axis=axis, keepdims=True)
    counts_exp = _expand_reduced(counts, a.shape, axis, True)
    return (grad_exp * mask / counts_exp,)


min_backward = _extrema_backward
max_backward = _extrema_backward


def var_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    a, mean_val, axis, keepdims, count, ddof = saved
    denom = count - ddof
    g_exp = _expand_reduced(grad_out, a.shape, axis, keepdims)
    m_exp = _expand_reduced(mean_val, a.shape, axis, True)
    return (2.0 * g_exp * (a - m_exp) / denom,)


def std_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    a, mean_val, out, axis, keepdims, count, ddof = saved
    denom = count - ddof
    g_exp = _expand_reduced(grad_out, a.shape, axis, keepdims)
    out_exp = _expand_reduced(out, a.shape, axis, keepdims)
    m_exp = _expand_reduced(mean_val, a.shape, axis, True)
    return (g_exp * (a - m_exp) / (out_exp * denom),)


def reshape_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    (input_shape,) = saved
    return (np.reshape(grad_out, input_shape).copy(),)


def transpose_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    (axes,) = saved
    if axes is None:
        return (np.transpose(grad_out).copy(),)
    inv_axes = tuple(int(i) for i in np.argsort(axes))
    return (np.transpose(grad_out, axes=inv_axes).copy(),)


def concatenate_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    sizes, axis, req_flags = saved
    split_points: list[int] = []
    acc = 0
    for size in sizes[:-1]:
        acc += size
        split_points.append(acc)
    chunks = np.split(grad_out, split_points, axis=axis)
    return tuple(
        chunk.copy() if req else None
        for chunk, req in zip(chunks, req_flags, strict=True)
    )


def stack_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    axis, req_flags = saved
    return tuple(
        np.take(grad_out, i, axis=axis).copy() if req else None
        for i, req in enumerate(req_flags)
    )


def split_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    input_shape, axis, start, end, dtype = saved
    grad_in = np.zeros(input_shape, dtype=dtype)
    slc = [slice(None)] * len(input_shape)
    slc[axis] = slice(start, end)
    grad_in[tuple(slc)] = grad_out
    return (grad_in,)


def getitem_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    input_shape, index, dtype = saved
    grad_in = np.zeros(input_shape, dtype=dtype)
    # np.add.at accumulates gradients for repeated/advanced indices.
    np.add.at(grad_in, index, grad_out)
    return (grad_in,)


def astype_backward(grad_out: NDArray, saved: tuple[Any, ...]) -> GradTuple:
    (src_dtype,) = saved
    return (grad_out.astype(src_dtype, copy=True),)
