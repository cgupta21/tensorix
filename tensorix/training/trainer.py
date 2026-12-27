"""Frontend-independent training engine with gradient accumulation and cancellation."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from tensorix.autograd.mode import is_grad_enabled, no_grad, set_grad_enabled
from tensorix.core import ops
from tensorix.core.tensor import Tensor
from tensorix.data.dataloader import DataLoader
from tensorix.exceptions import ConfigurationError, NumericalError
from tensorix.nn.module import Module
from tensorix.optim.base import Optimizer
from tensorix.optim.clip_grad import clip_grad_norm_
from tensorix.optim.schedulers import LRScheduler
from tensorix.training.callbacks import (
    Callback,
    EarlyStopping,
    HistoryCallback,
    TrainingEvent,
)

__all__ = ["Trainer"]

type MetricFn = Callable[[Tensor, Tensor], float]
type LossFn = Callable[[Tensor, Tensor], Tensor]


class Trainer:
    """Orchestrates model training, evaluation, and prediction on CPU."""

    model: Module
    loss_fn: LossFn
    optimizer: Optimizer
    scheduler: LRScheduler | None
    metrics: dict[str, MetricFn]
    callbacks: list[Callback]
    max_grad_norm: float | None
    error_if_nonfinite: bool
    accumulation_steps: int
    _cancel_requested: bool

    def __init__(
        self,
        model: Module,
        loss_fn: LossFn,
        optimizer: Optimizer,
        *,
        scheduler: LRScheduler | None = None,
        metrics: Mapping[str, MetricFn] | None = None,
        callbacks: Sequence[Callback] | None = None,
        max_grad_norm: float | None = None,
        error_if_nonfinite: bool = True,
        accumulation_steps: int = 1,
    ) -> None:
        if accumulation_steps <= 0 or isinstance(accumulation_steps, bool):
            raise ConfigurationError(
                f"accumulation_steps must be positive, got {accumulation_steps!r}."
            )
        if max_grad_norm is not None and max_grad_norm < 0.0:
            raise ConfigurationError(
                f"max_grad_norm must be >= 0 or None, got {max_grad_norm}."
            )
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.metrics = dict(metrics) if metrics is not None else {}
        self.callbacks = list(callbacks) if callbacks is not None else []
        for cb in self.callbacks:
            if isinstance(cb, EarlyStopping):
                cb.attach(self.model, self)
        self.max_grad_norm = max_grad_norm
        self.error_if_nonfinite = bool(error_if_nonfinite)
        self.accumulation_steps = accumulation_steps
        self._cancel_requested = False

    def request_cancel(self) -> None:
        """Request cooperative cancellation after the current batch/epoch."""
        self._cancel_requested = True

    def _is_cancelled(self) -> bool:
        return self._cancel_requested

    def _emit(self, hook: str, event: TrainingEvent) -> None:
        for cb in self.callbacks:
            getattr(cb, hook)(event)

    def _current_lrs(self) -> list[float]:
        return [float(g["lr"]) for g in self.optimizer.param_groups]

    def _check_finite_grads(self) -> None:
        for param in self.model.parameters():
            if param.grad is None:
                continue
            if not bool(np.all(np.isfinite(param.grad._data))):
                raise NumericalError("Non-finite gradient detected during training.")

    def _flush_optimizer_step(self) -> None:
        if self.max_grad_norm is not None:
            clip_grad_norm_(
                self.model.parameters(),
                self.max_grad_norm,
                error_if_nonfinite=self.error_if_nonfinite,
            )
        elif self.error_if_nonfinite:
            self._check_finite_grads()
        self.optimizer.step()
        self.optimizer.zero_grad()

    def fit(
        self,
        train_loader: DataLoader,
        epochs: int,
        *,
        val_loader: DataLoader | None = None,
        start_epoch: int = 0,
    ) -> dict[str, Any]:
        """Train ``model`` for ``epochs`` total epochs starting at ``start_epoch``."""
        if epochs < start_epoch:
            raise ConfigurationError(
                f"epochs ({epochs}) must be >= start_epoch ({start_epoch})."
            )
        self._cancel_requested = False
        history_cb = HistoryCallback()
        prev_training = self.model.training
        prev_grad = is_grad_enabled()

        cancelled = False
        completed_epoch = start_epoch
        try:
            self._emit(
                "on_train_begin", TrainingEvent("train_begin", epoch=start_epoch)
            )
            for epoch in range(start_epoch, epochs):
                if self._is_cancelled():
                    cancelled = True
                    break
                epoch_start = time.perf_counter()
                self._emit("on_epoch_begin", TrainingEvent("epoch_begin", epoch=epoch))

                self.model.train(True)
                self.optimizer.zero_grad()
                total_batches = len(train_loader)
                total_samples = 0
                weighted_loss = 0.0
                weighted_metrics: dict[str, float] = dict.fromkeys(self.metrics, 0.0)

                acc_steps = self.accumulation_steps
                window_start = 0
                for batch_idx, (x_batch, y_batch) in enumerate(train_loader):
                    if self._is_cancelled():
                        cancelled = True
                        break
                    self._emit(
                        "on_batch_begin",
                        TrainingEvent("batch_begin", epoch=epoch, batch=batch_idx),
                    )
                    batch_size = int(x_batch.shape[0])
                    # Exact window size handles incomplete final accumulation windows.
                    window_size = min(acc_steps, total_batches - window_start)

                    with set_grad_enabled(True):
                        preds = self.model(x_batch)
                        loss = self.loss_fn(preds, y_batch)
                        loss_val = float(loss.item())
                        if self.error_if_nonfinite and not math.isfinite(loss_val):
                            raise NumericalError(
                                f"Non-finite loss ({loss_val}) at epoch={epoch}, "
                                f"batch={batch_idx}."
                            )
                        scaled_loss = loss / float(window_size)
                        scaled_loss.backward()

                    weighted_loss += loss_val * batch_size
                    total_samples += batch_size
                    batch_metrics: dict[str, float] = {"loss": loss_val}
                    with no_grad():
                        for m_name, m_fn in self.metrics.items():
                            m_val = float(m_fn(preds, y_batch))
                            weighted_metrics[m_name] += m_val * batch_size
                            batch_metrics[m_name] = m_val

                    is_window_end = (batch_idx - window_start + 1) >= window_size
                    if is_window_end:
                        self._flush_optimizer_step()
                        window_start = batch_idx + 1

                    self._emit(
                        "on_batch_end",
                        TrainingEvent(
                            "batch_end",
                            epoch=epoch,
                            batch=batch_idx,
                            metrics=batch_metrics,
                            learning_rates=self._current_lrs(),
                        ),
                    )

                if cancelled:
                    break

                epoch_metrics: dict[str, float] = {
                    "train_loss": (
                        weighted_loss / total_samples
                        if total_samples > 0
                        else float("nan")
                    )
                }
                for m_name, m_sum in weighted_metrics.items():
                    epoch_metrics[f"train_{m_name}"] = (
                        m_sum / total_samples if total_samples > 0 else float("nan")
                    )

                if val_loader is not None:
                    val_stats = self.evaluate(val_loader)
                    epoch_metrics["val_loss"] = val_stats["loss"]
                    for k, v in val_stats.items():
                        if k != "loss":
                            epoch_metrics[f"val_{k}"] = v

                lrs_used = self._current_lrs()
                if self.scheduler is not None:
                    self.scheduler.step()

                elapsed = time.perf_counter() - epoch_start
                epoch_event = TrainingEvent(
                    "epoch_end",
                    epoch=epoch,
                    metrics=epoch_metrics,
                    learning_rates=lrs_used,
                    elapsed_seconds=elapsed,
                )
                history_cb.on_epoch_end(epoch_event)
                self._emit("on_epoch_end", epoch_event)
                completed_epoch = epoch + 1

            self._emit(
                "on_train_end",
                TrainingEvent(
                    "train_end",
                    epoch=completed_epoch,
                    cancelled=cancelled,
                ),
            )
        finally:
            self.model.train(prev_training)
            with set_grad_enabled(prev_grad):
                pass

        return {
            "history": history_cb.history,
            "completed_epoch": completed_epoch,
            "cancelled": cancelled,
        }

    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        """Evaluate ``model`` under ``eval()`` and ``no_grad()``."""
        prev_training = self.model.training
        total_samples = 0
        weighted_loss = 0.0
        weighted_metrics: dict[str, float] = dict.fromkeys(self.metrics, 0.0)
        try:
            self.model.eval()
            with no_grad():
                for x_batch, y_batch in loader:
                    batch_size = int(x_batch.shape[0])
                    preds = self.model(x_batch)
                    loss_val = float(self.loss_fn(preds, y_batch).item())
                    weighted_loss += loss_val * batch_size
                    total_samples += batch_size
                    for m_name, m_fn in self.metrics.items():
                        weighted_metrics[m_name] += (
                            float(m_fn(preds, y_batch)) * batch_size
                        )
        finally:
            self.model.train(prev_training)

        results: dict[str, float] = {
            "loss": (
                weighted_loss / total_samples if total_samples > 0 else float("nan")
            )
        }
        for m_name, m_sum in weighted_metrics.items():
            results[m_name] = (
                m_sum / total_samples if total_samples > 0 else float("nan")
            )
        return results

    def predict(self, loader: DataLoader) -> Tensor:
        """Generate predictions across ``loader`` under ``eval()`` and ``no_grad()``."""
        prev_training = self.model.training
        chunks: list[Tensor] = []
        try:
            self.model.eval()
            with no_grad():
                for batch in loader:
                    x_batch = batch[0] if isinstance(batch, tuple) else batch
                    chunks.append(self.model(x_batch))
        finally:
            self.model.train(prev_training)
        if not chunks:
            raise ConfigurationError("Cannot predict on an empty DataLoader.")
        return ops.concatenate(chunks, axis=0)
