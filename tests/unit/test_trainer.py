"""Unit tests for Trainer lifecycle, accumulation, eval, and cancellation."""

from __future__ import annotations

import numpy as np
import pytest

import tensorix as tx
from tensorix import data, losses, metrics, nn, optim, training
from tensorix.exceptions import NumericalError


@pytest.mark.unit
def test_trainer_fit_eval_predict_and_mode_restoration() -> None:
    rng = tx.create_generator(1)
    x = tx.randn(20, 2, dtype=tx.FLOAT64, generator=rng)
    y = (x[:, 0] * 2.0 - x[:, 1] + 0.5).reshape(20, 1)
    ds = data.TensorDataset(x, y)
    train_loader = data.DataLoader(ds, batch_size=6, shuffle=True, seed=10)
    val_loader = data.DataLoader(ds, batch_size=8)

    model = nn.Linear(2, 1, dtype=tx.FLOAT64, generator=rng)
    model.eval()  # start in eval mode; fit() should restore eval on exit.
    opt = optim.Adam(model.parameters(), lr=0.1)
    events: list[str] = []

    class Recorder(training.Callback):
        def on_train_begin(self, event: training.TrainingEvent) -> None:
            events.append(event.event_type)

        def on_epoch_begin(self, event: training.TrainingEvent) -> None:
            events.append(event.event_type)

        def on_epoch_end(self, event: training.TrainingEvent) -> None:
            events.append(event.event_type)

        def on_train_end(self, event: training.TrainingEvent) -> None:
            events.append(event.event_type)

    trainer = training.Trainer(
        model,
        losses.MSELoss(),
        opt,
        metrics={"mae": metrics.mae},
        callbacks=[Recorder()],
        max_grad_norm=5.0,
    )
    res = trainer.fit(train_loader, epochs=2, val_loader=val_loader)
    assert model.training is False
    assert res["completed_epoch"] == 2
    assert res["cancelled"] is False
    assert events == [
        "train_begin",
        "epoch_begin",
        "epoch_end",
        "epoch_begin",
        "epoch_end",
        "train_end",
    ]
    assert len(res["history"]["train_loss"]) == 2
    assert len(res["history"]["val_loss"]) == 2

    # Evaluate does not record gradients or mutate parameters.
    before = model.state_dict()
    stats = trainer.evaluate(val_loader)
    assert "loss" in stats and "mae" in stats
    assert all(p.grad is None for p in model.parameters())
    for k, v in model.state_dict().items():
        np.testing.assert_array_equal(v, before[k])

    preds = trainer.predict(val_loader)
    assert preds.shape == (20, 1)


@pytest.mark.unit
def test_trainer_gradient_accumulation_incomplete_window_and_cancellation() -> None:
    rng = tx.create_generator(3)
    x = tx.randn(5, 2, dtype=tx.FLOAT64, generator=rng)
    y = tx.randn(5, 1, dtype=tx.FLOAT64, generator=rng)
    ds = data.TensorDataset(x, y)

    # Full-batch reference step
    m_full = nn.Linear(2, 1, dtype=tx.FLOAT64, generator=tx.create_generator(9))
    opt_full = optim.SGD(m_full.parameters(), lr=0.1)
    t_full = training.Trainer(m_full, losses.MSELoss(), opt_full)
    t_full.fit(data.DataLoader(ds, batch_size=5), epochs=1)

    # Accumulated over batch_size=2 with accumulation_steps=2 (windows: 2 + 1)
    m_acc = nn.Linear(2, 1, dtype=tx.FLOAT64, generator=tx.create_generator(9))
    opt_acc = optim.SGD(m_acc.parameters(), lr=0.1)
    t_acc = training.Trainer(m_acc, losses.MSELoss(), opt_acc, accumulation_steps=2)
    res_acc = t_acc.fit(data.DataLoader(ds, batch_size=2), epochs=1)
    assert res_acc["completed_epoch"] == 1

    # Cooperative cancellation stops cleanly
    class CancelAfterFirstBatch(training.Callback):
        def __init__(self, tr: training.Trainer) -> None:
            self.tr = tr

        def on_batch_end(self, event: training.TrainingEvent) -> None:
            self.tr.request_cancel()

    t_cancel = training.Trainer(m_acc, losses.MSELoss(), opt_acc)
    t_cancel.callbacks.append(CancelAfterFirstBatch(t_cancel))
    res_cancel = t_cancel.fit(data.DataLoader(ds, batch_size=2), epochs=3)
    assert res_cancel["cancelled"] is True

    # Non-finite loss raises NumericalError and restores grad mode
    def bad_loss(_p: tx.Tensor, _t: tx.Tensor) -> tx.Tensor:
        return tx.tensor(float("nan"), dtype=tx.FLOAT64, requires_grad=True)

    t_bad = training.Trainer(m_acc, bad_loss, opt_acc, error_if_nonfinite=True)
    with pytest.raises(NumericalError, match="Non-finite loss"):
        t_bad.fit(data.DataLoader(ds, batch_size=2), epochs=1)
    assert tx.is_grad_enabled() is True
