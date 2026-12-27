"""Functional loss implementations preserving TENSORIX autograd."""

from __future__ import annotations

from typing import Any

import numpy as np

from tensorix.autograd.mode import is_grad_enabled
from tensorix.autograd.node import BackwardFn, Node
from tensorix.core.tensor import Tensor
from tensorix.exceptions import (
    ConfigurationError,
    DTypeError,
    NumericalError,
    ShapeError,
)
from tensorix.nn import functional as nn_fn

__all__ = [
    "bce_loss",
    "bce_with_logits_loss",
    "cross_entropy_loss",
    "huber_loss",
    "l1_loss",
    "mse_loss",
    "nll_loss",
]

type NDArray = np.ndarray[Any, Any]
VALID_REDUCTIONS = frozenset({"none", "mean", "sum"})


def _validate_reduction(reduction: str) -> str:
    if reduction not in VALID_REDUCTIONS:
        raise ConfigurationError(
            f"Invalid reduction {reduction!r}; expected one of 'none', 'mean', 'sum'."
        )
    return reduction


def _validate_float_pair(inp: Tensor, target: Tensor, name: str) -> None:
    if not isinstance(inp, Tensor) or not isinstance(target, Tensor):
        raise DTypeError(f"{name} expects Tensor arguments.")
    if not np.issubdtype(inp.dtype, np.floating):
        raise DTypeError(
            f"{name} requires floating-point input, got {inp.dtype.name!r}."
        )
    if inp.shape != target.shape:
        raise ShapeError(
            f"{name} shape mismatch: input {inp.shape} vs target {target.shape}."
        )


def _apply_reduction(loss: Tensor, reduction: str) -> Tensor:
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


def _attach_unary_node(
    out_arr: NDArray,
    op_name: str,
    inp: Tensor,
    saved: tuple[Any, ...],
    backward_fn: BackwardFn,
) -> Tensor:
    if is_grad_enabled() and inp.requires_grad:
        node = Node(op_name, (inp,), saved, backward_fn)
        out = Tensor._from_validated_ndarray(
            out_arr,
            device=inp.device,
            requires_grad=True,
            grad_fn=node,
        )
        node.output_id = id(out)
        return out
    return Tensor._from_validated_ndarray(out_arr, device=inp.device)


def mse_loss(
    inp: Tensor,
    target: Tensor,
    *,
    reduction: str = "mean",
) -> Tensor:
    """Mean squared error loss: ``(input - target)^2``."""
    _validate_reduction(reduction)
    _validate_float_pair(inp, target, "mse_loss")
    diff = inp - target
    return _apply_reduction(diff * diff, reduction)


def l1_loss(
    inp: Tensor,
    target: Tensor,
    *,
    reduction: str = "mean",
) -> Tensor:
    """Mean absolute error loss: ``|input - target|`` (subgradient 0 at 0)."""
    _validate_reduction(reduction)
    _validate_float_pair(inp, target, "l1_loss")
    return _apply_reduction(abs(inp - target), reduction)


def _huber_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    diff, delta = saved
    grad = np.where(np.abs(diff) <= delta, diff, delta * np.sign(diff))
    return (grad_out * grad.astype(grad_out.dtype, copy=False),)


def huber_loss(
    inp: Tensor,
    target: Tensor,
    *,
    reduction: str = "mean",
    delta: float = 1.0,
) -> Tensor:
    """Smooth Huber loss with transition threshold ``delta > 0``."""
    _validate_reduction(reduction)
    _validate_float_pair(inp, target, "huber_loss")
    if delta <= 0.0:
        raise ConfigurationError(f"huber_loss requires delta > 0, got {delta}.")

    diff = inp._data - target._data.astype(inp.dtype, copy=False)
    abs_diff = np.abs(diff)
    quad = 0.5 * diff * diff
    lin = delta * (abs_diff - 0.5 * delta)
    out_arr = np.asarray(np.where(abs_diff <= delta, quad, lin), dtype=inp.dtype)
    elem_loss = _attach_unary_node(
        out_arr, "huber_loss", inp, (diff, float(delta)), _huber_backward
    )
    return _apply_reduction(elem_loss, reduction)


def _bce_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    p_clamped, tgt = saved
    grad = (p_clamped - tgt) / (p_clamped * (1.0 - p_clamped))
    return (grad_out * grad.astype(grad_out.dtype, copy=False),)


def bce_loss(
    inp: Tensor,
    target: Tensor,
    *,
    reduction: str = "mean",
    eps: float = 1e-7,
) -> Tensor:
    """Binary cross-entropy on probabilities validated to lie in ``[0, 1]``."""
    _validate_reduction(reduction)
    _validate_float_pair(inp, target, "bce_loss")
    if eps <= 0.0 or eps >= 0.5:
        raise ConfigurationError(f"bce_loss requires 0 < eps < 0.5, got {eps}.")

    probs = inp._data
    if not np.all(np.isfinite(probs)) or np.any((probs < 0.0) | (probs > 1.0)):
        raise NumericalError(
            "bce_loss input probabilities must be finite and in [0, 1]."
        )

    tgt = target._data.astype(inp.dtype, copy=False)
    p_clamped = np.clip(probs, eps, 1.0 - eps).astype(inp.dtype, copy=False)
    out_arr = np.asarray(
        -(tgt * np.log(p_clamped) + (1.0 - tgt) * np.log(1.0 - p_clamped)),
        dtype=inp.dtype,
    )
    elem_loss = _attach_unary_node(
        out_arr, "bce_loss", inp, (p_clamped, tgt), _bce_backward
    )
    return _apply_reduction(elem_loss, reduction)


def _bce_logits_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    logits, tgt = saved
    pos_mask = logits >= 0
    sig = np.empty_like(logits)
    sig[pos_mask] = 1.0 / (1.0 + np.exp(-logits[pos_mask]))
    exp_neg = np.exp(logits[~pos_mask])
    sig[~pos_mask] = exp_neg / (1.0 + exp_neg)
    return (grad_out * (sig - tgt),)


def bce_with_logits_loss(
    inp: Tensor,
    target: Tensor,
    *,
    reduction: str = "mean",
) -> Tensor:
    """Numerically stable binary cross-entropy directly from raw logits.

    Formula:
        ``max(x, 0) - x * y + log(1 + exp(-|x|))``
    """
    _validate_reduction(reduction)
    _validate_float_pair(inp, target, "bce_with_logits_loss")

    logits = inp._data
    tgt = target._data.astype(inp.dtype, copy=False)
    out_arr = np.asarray(
        np.maximum(logits, 0.0) - logits * tgt + np.log1p(np.exp(-np.abs(logits))),
        dtype=inp.dtype,
    )
    elem_loss = _attach_unary_node(
        out_arr,
        "bce_with_logits_loss",
        inp,
        (logits, tgt),
        _bce_logits_backward,
    )
    return _apply_reduction(elem_loss, reduction)


def _nll_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    inp_shape, labels, dtype = saved
    grad_in = np.zeros(inp_shape, dtype=dtype)
    if len(inp_shape) == 1:
        grad_in[int(labels)] = -grad_out
    else:
        rows = np.arange(inp_shape[0])
        grad_in[rows, labels] = -grad_out
    return (grad_in,)


def nll_loss(
    inp: Tensor,
    target: Tensor,
    *,
    reduction: str = "mean",
) -> Tensor:
    """Negative log-likelihood loss for log-probabilities and integer labels."""
    _validate_reduction(reduction)
    if not isinstance(inp, Tensor) or not isinstance(target, Tensor):
        raise DTypeError("nll_loss expects Tensor arguments.")
    if not np.issubdtype(inp.dtype, np.floating):
        raise DTypeError(
            f"nll_loss requires floating-point log-probabilities, "
            f"got {inp.dtype.name!r}."
        )
    if not np.issubdtype(target.dtype, np.integer):
        raise DTypeError(
            f"nll_loss requires integer class labels, got {target.dtype.name!r}."
        )
    if inp.ndim not in (1, 2):
        raise ShapeError(
            f"nll_loss expects 1-D (C,) or 2-D (N, C) input, got shape {inp.shape}."
        )

    num_classes = inp.shape[-1]
    labels = target._data
    if inp.ndim == 1:
        if target.ndim != 0:
            raise ShapeError(
                f"nll_loss expects scalar target for 1-D input, got {target.shape}."
            )
        idx = int(labels.item())
        if idx < 0 or idx >= num_classes:
            raise ConfigurationError(
                f"Class index {idx} out of bounds for {num_classes} classes."
            )
        out_arr = np.asarray(-inp._data[idx], dtype=inp.dtype)
    else:
        if target.ndim != 1 or target.shape[0] != inp.shape[0]:
            raise ShapeError(
                f"nll_loss target shape {target.shape} incompatible with "
                f"input shape {inp.shape}."
            )
        if labels.size > 0 and (
            int(np.min(labels)) < 0 or int(np.max(labels)) >= num_classes
        ):
            raise ConfigurationError(
                f"Class indices must be in [0, {num_classes - 1}]."
            )
        rows = np.arange(inp.shape[0])
        out_arr = np.asarray(-inp._data[rows, labels], dtype=inp.dtype)

    elem_loss = _attach_unary_node(
        out_arr, "nll_loss", inp, (inp.shape, labels, inp.dtype), _nll_backward
    )
    return _apply_reduction(elem_loss, reduction)


def cross_entropy_loss(
    inp: Tensor,
    target: Tensor,
    *,
    reduction: str = "mean",
) -> Tensor:
    """Numerically stable cross-entropy from raw logits and integer class labels."""
    _validate_reduction(reduction)
    log_probs = nn_fn.log_softmax(inp, axis=-1)
    return nll_loss(log_probs, target, reduction=reduction)
