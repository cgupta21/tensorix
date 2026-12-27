"""Learning rate schedulers with validated state restoration."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from tensorix.exceptions import ConfigurationError
from tensorix.optim.base import Optimizer

__all__ = ["CosineAnnealingLR", "ExponentialLR", "LRScheduler", "StepLR"]


class LRScheduler:
    """Base class for epoch-based learning rate schedulers."""

    optimizer: Optimizer
    base_lrs: list[float]
    last_epoch: int
    _last_lr: list[float]

    def __init__(self, optimizer: Optimizer, last_epoch: int = -1) -> None:
        if not isinstance(optimizer, Optimizer):
            raise ConfigurationError(
                f"Expected Optimizer instance, got {type(optimizer).__name__}."
            )
        if last_epoch < -1:
            raise ConfigurationError(f"last_epoch must be >= -1, got {last_epoch}.")
        self.optimizer = optimizer
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self.last_epoch = last_epoch
        self._last_lr = list(self.base_lrs)

    def get_lr(self) -> list[float]:
        """Compute learning rates for the current ``last_epoch``."""
        raise NotImplementedError(f"{type(self).__name__} must implement get_lr().")

    def get_last_lr(self) -> list[float]:
        """Return the last computed learning rate per parameter group."""
        return list(self._last_lr)

    def step(self) -> None:
        """Advance scheduler by one step and update optimizer parameter groups."""
        self.last_epoch += 1
        values = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, values, strict=True):
            group["lr"] = float(lr)
        self._last_lr = [float(lr) for lr in values]

    def state_dict(self) -> dict[str, Any]:
        """Return serializable scheduler state."""
        return {
            "base_lrs": list(self.base_lrs),
            "last_epoch": int(self.last_epoch),
            "_last_lr": list(self._last_lr),
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Validate and restore scheduler state."""
        for key in ("base_lrs", "last_epoch", "_last_lr"):
            if key not in state_dict:
                raise ConfigurationError(
                    f"Scheduler state_dict missing required key {key!r}."
                )
        base_lrs = [float(x) for x in state_dict["base_lrs"]]
        last_lr = [float(x) for x in state_dict["_last_lr"]]
        if len(base_lrs) != len(self.optimizer.param_groups):
            raise ConfigurationError(
                "Scheduler base_lrs count does not match optimizer param groups."
            )
        if len(last_lr) != len(self.optimizer.param_groups):
            raise ConfigurationError(
                "Scheduler _last_lr count does not match optimizer param groups."
            )
        self.base_lrs = base_lrs
        self.last_epoch = int(state_dict["last_epoch"])
        self._last_lr = last_lr
        for group, lr in zip(self.optimizer.param_groups, self._last_lr, strict=True):
            group["lr"] = lr


class StepLR(LRScheduler):
    """Decay learning rate by ``gamma`` every ``step_size`` epochs."""

    step_size: int
    gamma: float

    def __init__(
        self,
        optimizer: Optimizer,
        step_size: int,
        gamma: float = 0.1,
        last_epoch: int = -1,
    ) -> None:
        if (
            isinstance(step_size, bool)
            or not isinstance(step_size, int)
            or step_size <= 0
        ):
            raise ConfigurationError(
                f"step_size must be a positive int, got {step_size!r}."
            )
        if gamma <= 0.0:
            raise ConfigurationError(f"gamma must be > 0, got {gamma}.")
        super().__init__(optimizer, last_epoch=last_epoch)
        self.step_size = step_size
        self.gamma = float(gamma)

    def get_lr(self) -> list[float]:
        factor = self.gamma ** (self.last_epoch // self.step_size)
        return [base_lr * factor for base_lr in self.base_lrs]


class ExponentialLR(LRScheduler):
    """Decay learning rate by ``gamma`` every epoch."""

    gamma: float

    def __init__(
        self,
        optimizer: Optimizer,
        gamma: float,
        last_epoch: int = -1,
    ) -> None:
        if gamma <= 0.0:
            raise ConfigurationError(f"gamma must be > 0, got {gamma}.")
        super().__init__(optimizer, last_epoch=last_epoch)
        self.gamma = float(gamma)

    def get_lr(self) -> list[float]:
        factor = self.gamma ** max(self.last_epoch, 0)
        return [base_lr * factor for base_lr in self.base_lrs]


class CosineAnnealingLR(LRScheduler):
    """Cosine annealing schedule from ``base_lr`` down to ``eta_min``."""

    t_max: int
    eta_min: float

    def __init__(
        self,
        optimizer: Optimizer,
        t_max: int,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        if isinstance(t_max, bool) or not isinstance(t_max, int) or t_max <= 0:
            raise ConfigurationError(f"t_max must be a positive int, got {t_max!r}.")
        if eta_min < 0.0:
            raise ConfigurationError(f"eta_min must be >= 0, got {eta_min}.")
        super().__init__(optimizer, last_epoch=last_epoch)
        self.t_max = t_max
        self.eta_min = float(eta_min)

    def get_lr(self) -> list[float]:
        progress = min(max(self.last_epoch, 0), self.t_max) / float(self.t_max)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [
            self.eta_min + (base_lr - self.eta_min) * cosine
            for base_lr in self.base_lrs
        ]
