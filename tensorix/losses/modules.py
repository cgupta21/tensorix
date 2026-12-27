"""Class-based loss modules for TENSORIX."""

from __future__ import annotations

from tensorix.core.tensor import Tensor
from tensorix.exceptions import ConfigurationError
from tensorix.losses import functional as fn
from tensorix.nn.module import Module

__all__ = [
    "BCELoss",
    "BCEWithLogitsLoss",
    "CrossEntropyLoss",
    "HuberLoss",
    "L1Loss",
    "MSELoss",
    "NLLLoss",
]


class _Loss(Module):
    reduction: str

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in fn.VALID_REDUCTIONS:
            raise ConfigurationError(
                f"Invalid reduction {reduction!r}; expected 'none', 'mean', or 'sum'."
            )
        self.reduction = reduction

    def extra_repr(self) -> str:
        return f"reduction={self.reduction!r}"


class MSELoss(_Loss):
    """Mean squared error loss module."""

    def forward(self, inp: Tensor, target: Tensor) -> Tensor:
        return fn.mse_loss(inp, target, reduction=self.reduction)


class L1Loss(_Loss):
    """Mean absolute error (L1) loss module."""

    def forward(self, inp: Tensor, target: Tensor) -> Tensor:
        return fn.l1_loss(inp, target, reduction=self.reduction)


class BCELoss(_Loss):
    """Binary cross-entropy loss module on probabilities in ``[0, 1]``."""

    eps: float

    def __init__(self, reduction: str = "mean", eps: float = 1e-7) -> None:
        super().__init__(reduction=reduction)
        self.eps = eps

    def forward(self, inp: Tensor, target: Tensor) -> Tensor:
        return fn.bce_loss(inp, target, reduction=self.reduction, eps=self.eps)


class BCEWithLogitsLoss(_Loss):
    """Numerically stable binary cross-entropy loss module from raw logits."""

    def forward(self, inp: Tensor, target: Tensor) -> Tensor:
        return fn.bce_with_logits_loss(inp, target, reduction=self.reduction)


class NLLLoss(_Loss):
    """Negative log-likelihood loss module for log-probabilities."""

    def forward(self, inp: Tensor, target: Tensor) -> Tensor:
        return fn.nll_loss(inp, target, reduction=self.reduction)


class CrossEntropyLoss(_Loss):
    """Numerically stable cross-entropy loss module from raw logits."""

    def forward(self, inp: Tensor, target: Tensor) -> Tensor:
        return fn.cross_entropy_loss(inp, target, reduction=self.reduction)


class HuberLoss(_Loss):
    """Smooth Huber loss module."""

    delta: float

    def __init__(self, reduction: str = "mean", delta: float = 1.0) -> None:
        super().__init__(reduction=reduction)
        if delta <= 0.0:
            raise ConfigurationError(f"HuberLoss requires delta > 0, got {delta}.")
        self.delta = float(delta)

    def forward(self, inp: Tensor, target: Tensor) -> Tensor:
        return fn.huber_loss(inp, target, reduction=self.reduction, delta=self.delta)

    def extra_repr(self) -> str:
        return f"reduction={self.reduction!r}, delta={self.delta}"
