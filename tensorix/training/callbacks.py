"""Structured lifecycle callbacks and history tracking for TENSORIX Trainer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from tensorix.exceptions import ConfigurationError

if TYPE_CHECKING:
    from tensorix.nn.module import Module
    from tensorix.training.trainer import Trainer

__all__ = [
    "Callback",
    "EarlyStopping",
    "HistoryCallback",
    "ProgressCallback",
    "TrainingEvent",
]


@dataclass(frozen=True, slots=True)
class TrainingEvent:
    """Structured event payload suitable for logging or future API streaming."""

    event_type: str
    epoch: int | None = None
    batch: int | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    learning_rates: list[float] = field(default_factory=list)
    elapsed_seconds: float | None = None
    cancelled: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "event_type": self.event_type,
            "epoch": self.epoch,
            "batch": self.batch,
            "metrics": dict(self.metrics),
            "learning_rates": list(self.learning_rates),
            "elapsed_seconds": self.elapsed_seconds,
            "cancelled": self.cancelled,
        }


class Callback:
    """Base lifecycle hook interface invoked by :class:`Trainer`."""

    def on_train_begin(self, event: TrainingEvent) -> None:
        """Called once before the first epoch starts."""

    def on_train_end(self, event: TrainingEvent) -> None:
        """Called once after training finishes or is cancelled."""

    def on_epoch_begin(self, event: TrainingEvent) -> None:
        """Called at the start of each epoch."""

    def on_epoch_end(self, event: TrainingEvent) -> None:
        """Called at the end of each epoch with aggregated metrics."""

    def on_batch_begin(self, event: TrainingEvent) -> None:
        """Called before processing a training mini-batch."""

    def on_batch_end(self, event: TrainingEvent) -> None:
        """Called after processing a training mini-batch."""


class EarlyStopping(Callback):
    """Stop training when a monitored metric stops improving.

    Note
    ----
    When ``restore_best_weights=True``, restoring the best model snapshot
    updates **model parameters and persistent buffers only**. It does not
    roll back optimizer momentum/moment buffers or scheduler epoch counters.
    Save a full training checkpoint if exact resumable state is required.
    """

    monitor: str
    mode: str
    patience: int
    min_delta: float
    restore_best_weights: bool
    best_score: float | None
    best_epoch: int | None
    best_state: dict[str, np.ndarray[Any, Any]] | None
    wait: int
    stopped_epoch: int | None
    _model: Module | None
    _trainer: Trainer | None

    def __init__(
        self,
        monitor: str = "val_loss",
        mode: str = "min",
        patience: int = 5,
        min_delta: float = 0.0,
        restore_best_weights: bool = True,
    ) -> None:
        if mode not in ("min", "max"):
            raise ConfigurationError(
                f"EarlyStopping mode must be 'min' or 'max', got {mode!r}."
            )
        if patience < 0:
            raise ConfigurationError(f"patience must be >= 0, got {patience}.")
        if min_delta < 0.0:
            raise ConfigurationError(f"min_delta must be >= 0, got {min_delta}.")
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.min_delta = float(min_delta)
        self.restore_best_weights = bool(restore_best_weights)
        self.best_score = None
        self.best_epoch = None
        self.best_state = None
        self.wait = 0
        self.stopped_epoch = None
        self._model = None
        self._trainer = None

    def attach(self, model: Module, trainer: Trainer) -> None:
        """Bind owning model and trainer references."""
        self._model = model
        self._trainer = trainer

    def _is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < self.best_score - self.min_delta
        return score > self.best_score + self.min_delta

    def on_train_begin(self, event: TrainingEvent) -> None:
        self.best_score = None
        self.best_epoch = None
        self.best_state = None
        self.wait = 0
        self.stopped_epoch = None

    def on_epoch_end(self, event: TrainingEvent) -> None:
        if self.monitor not in event.metrics:
            return
        score = float(event.metrics[self.monitor])
        if self._is_improvement(score):
            self.best_score = score
            self.best_epoch = event.epoch
            self.wait = 0
            if self.restore_best_weights and self._model is not None:
                self.best_state = {
                    k: v.copy() for k, v in self._model.state_dict().items()
                }
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = event.epoch
                if self._trainer is not None:
                    self._trainer.request_cancel()

    def on_train_end(self, event: TrainingEvent) -> None:
        if (
            self.restore_best_weights
            and self.best_state is not None
            and self._model is not None
        ):
            self._model.load_state_dict(self.best_state, strict=True)


class HistoryCallback(Callback):
    """Records per-epoch loss, metrics, learning rates, and elapsed times."""

    history: dict[str, list[Any]]

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "lr": [],
            "epoch_time_s": [],
        }

    def on_epoch_end(self, event: TrainingEvent) -> None:
        for key, value in event.metrics.items():
            if key not in self.history:
                self.history[key] = []
            self.history[key].append(value)
        if event.learning_rates:
            self.history["lr"].append(list(event.learning_rates))
        if event.elapsed_seconds is not None:
            self.history["epoch_time_s"].append(event.elapsed_seconds)


class ProgressCallback(Callback):
    """Forwards structured lifecycle events to a caller-supplied sink callable."""

    sink: Callable[[TrainingEvent], None]

    def __init__(self, sink: Callable[[TrainingEvent], None]) -> None:
        self.sink = sink

    def on_train_begin(self, event: TrainingEvent) -> None:
        self.sink(event)

    def on_train_end(self, event: TrainingEvent) -> None:
        self.sink(event)

    def on_epoch_begin(self, event: TrainingEvent) -> None:
        self.sink(event)

    def on_epoch_end(self, event: TrainingEvent) -> None:
        self.sink(event)

    def on_batch_begin(self, event: TrainingEvent) -> None:
        self.sink(event)

    def on_batch_end(self, event: TrainingEvent) -> None:
        self.sink(event)
