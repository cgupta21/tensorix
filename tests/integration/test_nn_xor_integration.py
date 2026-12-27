"""Integration test: learn XOR with a TENSORIX MLP and manual SGD."""

from __future__ import annotations

import numpy as np
import pytest

import tensorix as tx
from tensorix import nn


@pytest.mark.integration
def test_xor_multilayer_network_converges() -> None:
    rng = tx.create_generator(42)
    x = tx.tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=tx.FLOAT64,
    )
    y = tx.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=tx.FLOAT64)

    model = nn.Sequential(
        nn.Linear(2, 8, dtype=tx.FLOAT64, generator=rng),
        nn.Tanh(),
        nn.Linear(8, 1, dtype=tx.FLOAT64, generator=rng),
        nn.Sigmoid(),
    )

    lr = 1.0
    initial_loss: float | None = None
    final_loss = 1.0
    for _ in range(1500):
        pred = model(x)
        diff = pred - y
        loss = (diff * diff).mean()
        if initial_loss is None:
            initial_loss = float(loss.item())
        final_loss = float(loss.item())

        model.zero_grad()
        loss.backward()
        for param in model.parameters():
            assert param.grad is not None
            param.set_data(param.numpy() - lr * param.grad.numpy())

    preds = model(x).numpy()
    binary = (preds >= 0.5).astype(np.float64)
    acc = float(np.mean(binary == y.numpy()))

    assert initial_loss is not None
    assert final_loss < initial_loss * 0.05
    assert acc == 1.0
