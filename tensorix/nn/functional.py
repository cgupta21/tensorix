"""Functional neural network activations preserving autograd graphs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from tensorix.autograd.mode import is_grad_enabled
from tensorix.autograd.node import BackwardFn, Node
from tensorix.core import ops
from tensorix.core.tensor import Tensor
from tensorix.exceptions import ConfigurationError, DTypeError, ShapeError

__all__ = [
    "gelu",
    "leaky_relu",
    "log_softmax",
    "relu",
    "sigmoid",
    "softmax",
    "tanh",
]

type NDArray = np.ndarray[Any, Any]


def _ensure_float_tensor(x: Tensor, op_name: str) -> Tensor:
    if not isinstance(x, Tensor):
        raise DTypeError(f"{op_name} expects a Tensor, got {type(x).__name__}.")
    if not np.issubdtype(x.dtype, np.floating):
        raise DTypeError(
            f"{op_name} requires a floating-point tensor, got {x.dtype.name!r}."
        )
    return x


def _attach_node(
    out_arr: NDArray,
    op_name: str,
    x: Tensor,
    saved: tuple[Any, ...],
    backward_fn: BackwardFn,
) -> Tensor:
    if is_grad_enabled() and x.requires_grad:
        node = Node(op_name, (x,), saved, backward_fn)
        out = Tensor._from_validated_ndarray(
            out_arr,
            device=x.device,
            requires_grad=True,
            grad_fn=node,
        )
        node.output_id = id(out)
        return out
    return Tensor._from_validated_ndarray(out_arr, device=x.device)


def _normalize_axis(axis: int, ndim: int) -> int:
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise ShapeError(f"Axis must be an integer, got {axis!r}.")
    norm = axis + ndim if axis < 0 else axis
    if norm < 0 or norm >= ndim:
        raise ShapeError(
            f"Axis {axis} is out of bounds for tensor with {ndim} dimensions."
        )
    return norm


# ----------------------------------------------------------------------
# ReLU & Leaky ReLU
# ----------------------------------------------------------------------
def _relu_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    (x_arr,) = saved
    # Subgradient convention: 0 at x == 0.
    return (np.where(x_arr > 0, grad_out, np.zeros_like(grad_out)),)


def relu(x: Tensor) -> Tensor:
    """Rectified linear unit: ``max(0, x)`` (subgradient ``0`` at ``x == 0``)."""
    tx = _ensure_float_tensor(x, "relu")
    out_arr = np.maximum(tx._data, 0)
    return _attach_node(
        np.asarray(out_arr, dtype=tx.dtype), "relu", tx, (tx._data,), _relu_backward
    )


def _leaky_relu_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    x_arr, slope = saved
    # Subgradient convention: slope at x <= 0.
    grad_scale = np.where(x_arr > 0, 1.0, slope).astype(grad_out.dtype, copy=False)
    return (grad_out * grad_scale,)


def leaky_relu(x: Tensor, negative_slope: float = 0.01) -> Tensor:
    """Leaky ReLU: ``x`` if ``x > 0`` else ``negative_slope * x``."""
    tx = _ensure_float_tensor(x, "leaky_relu")
    slope = float(negative_slope)
    out_arr = np.where(tx._data > 0, tx._data, tx._data * slope)
    return _attach_node(
        np.asarray(out_arr, dtype=tx.dtype),
        "leaky_relu",
        tx,
        (tx._data, slope),
        _leaky_relu_backward,
    )


# ----------------------------------------------------------------------
# Sigmoid (numerically stable piecewise formulation)
# ----------------------------------------------------------------------
def _sigmoid_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    (out_arr,) = saved
    return (grad_out * out_arr * (1.0 - out_arr),)


def sigmoid(x: Tensor) -> Tensor:
    """Numerically stable logistic sigmoid avoiding ``exp`` overflow."""
    tx = _ensure_float_tensor(x, "sigmoid")
    arr = tx._data
    pos_mask = arr >= 0
    out_arr = np.empty_like(arr)
    out_arr[pos_mask] = 1.0 / (1.0 + np.exp(-arr[pos_mask]))
    exp_neg = np.exp(arr[~pos_mask])
    out_arr[~pos_mask] = exp_neg / (1.0 + exp_neg)
    return _attach_node(out_arr, "sigmoid", tx, (out_arr,), _sigmoid_backward)


# ----------------------------------------------------------------------
# Tanh & GELU
# ----------------------------------------------------------------------
def tanh(x: Tensor) -> Tensor:
    """Elementwise hyperbolic tangent."""
    tx = _ensure_float_tensor(x, "tanh")
    return ops.tanh(tx)


def gelu(x: Tensor, *, approximate: str = "tanh") -> Tensor:
    """Gaussian Error Linear Unit (Hendrycks-Gimpel ``tanh`` approximation).

    Formula:
        ``0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))``

    Composed directly from differentiable ``Tensor`` operations so the
    custom autograd graph is preserved.
    """
    tx = _ensure_float_tensor(x, "gelu")
    if approximate != "tanh":
        raise ConfigurationError(
            f"Unsupported GELU approximation {approximate!r}; only 'tanh' is "
            "supported in Phase 04."
        )
    scale = math.sqrt(2.0 / math.pi)
    inner = (tx + 0.044715 * (tx * tx * tx)) * scale
    return 0.5 * tx * (1.0 + ops.tanh(inner))


# ----------------------------------------------------------------------
# Softmax & LogSoftmax (max-shifted for numerical stability)
# ----------------------------------------------------------------------
def _softmax_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    out_arr, axis = saved
    dot = np.sum(grad_out * out_arr, axis=axis, keepdims=True)
    return (out_arr * (grad_out - dot),)


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Numerically stable softmax along ``axis`` using max-shift stabilization."""
    tx = _ensure_float_tensor(x, "softmax")
    if tx.ndim == 0:
        out_arr = np.ones((), dtype=tx.dtype)
        return _attach_node(
            out_arr, "softmax", tx, (out_arr, 0), lambda g, _s: (np.zeros_like(g),)
        )
    norm_axis = _normalize_axis(axis, tx.ndim)
    shifted = tx._data - np.max(tx._data, axis=norm_axis, keepdims=True)
    exps = np.exp(shifted)
    out_arr = np.asarray(
        exps / np.sum(exps, axis=norm_axis, keepdims=True), dtype=tx.dtype
    )
    return _attach_node(out_arr, "softmax", tx, (out_arr, norm_axis), _softmax_backward)


def _log_softmax_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    log_probs, axis = saved
    probs = np.exp(log_probs)
    sum_g = np.sum(grad_out, axis=axis, keepdims=True)
    return (grad_out - probs * sum_g,)


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Numerically stable log-softmax using the log-sum-exp shift trick."""
    tx = _ensure_float_tensor(x, "log_softmax")
    if tx.ndim == 0:
        out_arr = np.zeros((), dtype=tx.dtype)
        return _attach_node(
            out_arr,
            "log_softmax",
            tx,
            (out_arr, 0),
            lambda g, _s: (np.zeros_like(g),),
        )
    norm_axis = _normalize_axis(axis, tx.ndim)
    shifted = tx._data - np.max(tx._data, axis=norm_axis, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=norm_axis, keepdims=True))
    out_arr = np.asarray(shifted - log_sum_exp, dtype=tx.dtype)
    return _attach_node(
        out_arr, "log_softmax", tx, (out_arr, norm_axis), _log_softmax_backward
    )
