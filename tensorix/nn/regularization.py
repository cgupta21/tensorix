"""Regularization layers (Dropout, Dropout2d) and L1/L2 penalties."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from tensorix.autograd.mode import is_grad_enabled
from tensorix.autograd.node import Node
from tensorix.core.tensor import Tensor
from tensorix.exceptions import ConfigurationError, DTypeError, ShapeError
from tensorix.nn.module import Module
from tensorix.utils.random import get_generator

__all__ = ["Dropout", "Dropout2d", "l1_penalty", "l2_penalty"]

type NDArray = np.ndarray[Any, Any]


def _dropout_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    (mask,) = saved
    return (grad_out * mask,)


def _validate_p(p: float) -> float:
    if isinstance(p, bool) or not (0.0 <= float(p) < 1.0):
        raise ConfigurationError(f"Dropout probability p must be in [0, 1), got {p!r}.")
    return float(p)


class Dropout(Module):
    """Inverted dropout layer active only during training mode."""

    p: float
    generator: np.random.Generator | None

    def __init__(
        self,
        p: float = 0.5,
        *,
        generator: np.random.Generator | None = None,
    ) -> None:
        super().__init__()
        self.p = _validate_p(p)
        self.generator = generator

    def forward(self, x: Tensor) -> Tensor:
        if not np.issubdtype(x.dtype, np.floating):
            raise DTypeError(
                f"Dropout requires floating-point input, got {x.dtype.name!r}."
            )
        if not self.training or self.p == 0.0:
            return x
        rng = get_generator() if self.generator is None else self.generator
        keep = 1.0 - self.p
        mask = (rng.random(x.shape) >= self.p).astype(x.dtype) / np.asarray(
            keep, dtype=x.dtype
        )
        out_arr = np.asarray(x._data * mask, dtype=x.dtype)
        if is_grad_enabled() and x.requires_grad:
            node = Node("dropout", (x,), (mask,), _dropout_backward)
            out = Tensor._from_validated_ndarray(
                out_arr, device=x.device, requires_grad=True, grad_fn=node
            )
            node.output_id = id(out)
            return out
        return Tensor._from_validated_ndarray(out_arr, device=x.device)

    def extra_repr(self) -> str:
        return f"p={self.p}"


class Dropout2d(Module):
    """Spatial channel-wise inverted dropout over 4-D NCHW tensors."""

    p: float
    generator: np.random.Generator | None

    def __init__(
        self,
        p: float = 0.5,
        *,
        generator: np.random.Generator | None = None,
    ) -> None:
        super().__init__()
        self.p = _validate_p(p)
        self.generator = generator

    def forward(self, x: Tensor) -> Tensor:
        if not np.issubdtype(x.dtype, np.floating):
            raise DTypeError(
                f"Dropout2d requires floating-point input, got {x.dtype.name!r}."
            )
        if x.ndim != 4:
            raise ShapeError(f"Dropout2d expects 4-D NCHW input, got {x.shape}.")
        if not self.training or self.p == 0.0:
            return x
        rng = get_generator() if self.generator is None else self.generator
        keep = 1.0 - self.p
        n, c, _, _ = x.shape
        mask = (rng.random((n, c, 1, 1)) >= self.p).astype(x.dtype) / np.asarray(
            keep, dtype=x.dtype
        )
        out_arr = np.asarray(x._data * mask, dtype=x.dtype)
        if is_grad_enabled() and x.requires_grad:
            node = Node("dropout2d", (x,), (mask,), _dropout_backward)
            out = Tensor._from_validated_ndarray(
                out_arr, device=x.device, requires_grad=True, grad_fn=node
            )
            node.output_id = id(out)
            return out
        return Tensor._from_validated_ndarray(out_arr, device=x.device)

    def extra_repr(self) -> str:
        return f"p={self.p}"


def _unique_params(parameters: Iterable[Tensor]) -> list[Tensor]:
    seen: set[int] = set()
    unique: list[Tensor] = []
    for p in parameters:
        if id(p) in seen:
            continue
        seen.add(id(p))
        unique.append(p)
    return unique


def l1_penalty(parameters: Iterable[Tensor], lambd: float) -> Tensor:
    """Compute differentiable L1 regularization penalty ``lambd * sum(|p|)``."""
    if lambd < 0.0:
        raise ConfigurationError(f"L1 lambda must be >= 0, got {lambd}.")
    params = _unique_params(parameters)
    if not params:
        return Tensor(0.0)
    total = abs(params[0]).sum()
    for p in params[1:]:
        total = total + abs(p).sum()
    return total * float(lambd)


def l2_penalty(parameters: Iterable[Tensor], lambd: float) -> Tensor:
    """Compute differentiable L2 regularization penalty ``lambd * sum(p^2)``."""
    if lambd < 0.0:
        raise ConfigurationError(f"L2 lambda must be >= 0, got {lambd}.")
    params = _unique_params(parameters)
    if not params:
        return Tensor(0.0)
    total = (params[0] * params[0]).sum()
    for p in params[1:]:
        total = total + (p * p).sum()
    return total * float(lambd)
