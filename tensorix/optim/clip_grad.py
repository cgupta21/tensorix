"""Gradient clipping utilities with shared-parameter deduplication."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from tensorix.core.tensor import Tensor
from tensorix.exceptions import ConfigurationError, NumericalError

__all__ = ["clip_grad_norm_", "clip_grad_value_"]


def _unique_params_with_grad(parameters: Iterable[Tensor]) -> list[Tensor]:
    seen: set[int] = set()
    unique: list[Tensor] = []
    for param in parameters:
        pid = id(param)
        if pid in seen or param.grad is None:
            continue
        seen.add(pid)
        unique.append(param)
    return unique


def clip_grad_norm_(
    parameters: Iterable[Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    *,
    error_if_nonfinite: bool = False,
) -> float:
    """Clip global gradient norm across unique parameters in-place.

    Returns the original unclipped total norm.
    """
    if max_norm < 0.0:
        raise ConfigurationError(f"max_norm must be >= 0, got {max_norm}.")
    if norm_type <= 0.0:
        raise ConfigurationError(f"norm_type must be > 0, got {norm_type}.")

    params = _unique_params_with_grad(parameters)
    if not params:
        return 0.0

    if math.isinf(norm_type):
        total_norm = float(
            max(
                float(np.max(np.abs(p.grad._data)))
                for p in params
                if p.grad is not None
            )
        )
    else:
        norms = [
            float(
                np.linalg.norm(p.grad._data.ravel().astype(np.float64), ord=norm_type)
            )
            for p in params
            if p.grad is not None
        ]
        total_norm = float(
            np.linalg.norm(np.array(norms, dtype=np.float64), ord=norm_type)
        )

    if error_if_nonfinite and not math.isfinite(total_norm):
        raise NumericalError(
            f"Total gradient norm of order {norm_type} is non-finite ({total_norm})."
        )

    if total_norm > max_norm and math.isfinite(total_norm):
        clip_coef = max_norm / (total_norm + 1e-6)
        if clip_coef < 1.0:
            for p in params:
                assert p.grad is not None
                scaled = (p.grad._data * clip_coef).astype(p.grad.dtype, copy=False)
                p._grad = Tensor._from_validated_ndarray(scaled, device=p.device)

    return total_norm


def clip_grad_value_(
    parameters: Iterable[Tensor],
    clip_value: float,
) -> None:
    """Clip gradients elementwise to ``[-clip_value, clip_value]`` in-place."""
    if clip_value < 0.0:
        raise ConfigurationError(f"clip_value must be >= 0, got {clip_value}.")
    val = float(clip_value)
    for p in _unique_params_with_grad(parameters):
        assert p.grad is not None
        clipped = np.clip(p.grad._data, -val, val).astype(p.grad.dtype, copy=False)
        p._grad = Tensor._from_validated_ndarray(clipped, device=p.device)
