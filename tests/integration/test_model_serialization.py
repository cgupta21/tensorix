"""Integration tests: safe model save/load and deterministic BN+Dropout resume."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import tensorix as tx
from tensorix import data, losses, nn, optim, serialization, training
from tensorix.exceptions import SerializationError


@pytest.mark.integration
def test_safe_model_save_load_round_trip_and_rejection(tmp_path: Path) -> None:
    rng = tx.create_generator(42)
    model = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1, generator=rng),
        nn.BatchNorm2d(4),
        nn.ReLU(),
        nn.Dropout2d(p=0.2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 2, generator=rng),
    )
    x = tx.randn(4, 1, 6, 6, generator=rng)
    model.train()
    _ = model(x)  # populate running stats
    model.eval()
    expected = model(x).numpy()

    out_dir = tmp_path / "saved_cnn"
    serialization.save_model(model, out_dir)
    restored = serialization.load_model(out_dir)
    assert isinstance(restored, nn.Sequential)
    restored.eval()
    np.testing.assert_array_equal(restored(x).numpy(), expected)

    # Custom unsupported module rejected explicitly
    class CustomMod(nn.Module):
        def forward(self, inp: tx.Tensor) -> tx.Tensor:
            return inp

    with pytest.raises(SerializationError, match="Unsupported module"):
        serialization.save_model(CustomMod(), tmp_path / "custom")

    # Tampered schema version rejected
    meta_path = out_dir / "model.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["schema_version"] = 99
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(SerializationError, match="schema"):
        serialization.load_model(out_dir)


@pytest.mark.integration
def test_deterministic_resume_with_dropout_and_batchnorm(tmp_path: Path) -> None:
    rng = tx.create_generator(5)
    x = tx.randn(16, 4, dtype=tx.FLOAT64, generator=rng)
    y = tx.randn(16, 2, dtype=tx.FLOAT64, generator=rng)
    ds = data.TensorDataset(x, y)

    def build_model() -> nn.Sequential:
        g = tx.create_generator(7)
        return nn.Sequential(
            nn.Linear(4, 8, dtype=tx.FLOAT64, generator=g),
            nn.BatchNorm1d(8, dtype=tx.FLOAT64),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(8, 2, dtype=tx.FLOAT64, generator=g),
        )

    # Uninterrupted 4 epochs
    tx.set_seed(123)
    m_full = build_model()
    o_full = optim.Adam(m_full.parameters(), lr=0.05)
    l_full = data.DataLoader(ds, batch_size=8, shuffle=True, seed=11)
    training.Trainer(m_full, losses.MSELoss(), o_full).fit(l_full, epochs=4)

    # 2 epochs -> checkpoint -> resume -> 2 epochs
    tx.set_seed(123)
    m_a = build_model()
    o_a = optim.Adam(m_a.parameters(), lr=0.05)
    l_a = data.DataLoader(ds, batch_size=8, shuffle=True, seed=11)
    res_a = training.Trainer(m_a, losses.MSELoss(), o_a).fit(l_a, epochs=2)
    ckpt = tmp_path / "bn_drop_ckpt"
    serialization.save_checkpoint(
        ckpt,
        model=m_a,
        optimizer=o_a,
        dataloader=l_a,
        completed_epoch=res_a["completed_epoch"],
    )

    m_b = build_model()
    o_b = optim.Adam(m_b.parameters(), lr=0.99)
    l_b = data.DataLoader(ds, batch_size=8, shuffle=True, seed=0)
    meta = serialization.load_checkpoint(ckpt, model=m_b, optimizer=o_b, dataloader=l_b)
    training.Trainer(m_b, losses.MSELoss(), o_b).fit(
        l_b, epochs=4, start_epoch=meta["completed_epoch"]
    )

    for k, v in m_full.state_dict().items():
        np.testing.assert_allclose(m_b.state_dict()[k], v, rtol=1e-12, atol=1e-12)


@pytest.mark.unit
def test_conv2d_tiny_memory_budget_handles_oversized_window() -> None:
    rng = tx.create_generator(3)
    x = tx.randn(3, 2, 5, 5, dtype=tx.FLOAT64, generator=rng)
    w = tx.randn(2, 2, 3, 3, dtype=tx.FLOAT64, generator=rng)
    # Budget of 1 byte forces chunk_size = 1 sample without crashing.
    out_small = nn.conv2d(x, w, padding=1, memory_budget_bytes=1)
    out_full = nn.conv2d(x, w, padding=1)
    np.testing.assert_allclose(out_small.numpy(), out_full.numpy(), rtol=1e-12)


@pytest.mark.integration
def test_model_serialization_all_builtin_layers(tmp_path: Path) -> None:
    rng = tx.create_generator(19)
    full = nn.Sequential(
        nn.Conv2d(1, 2, kernel_size=3, padding=1, generator=rng),
        nn.BatchNorm2d(2),
        nn.ReLU(),
        nn.LeakyReLU(0.1),
        nn.Sigmoid(),
        nn.Tanh(),
        nn.GELU(),
        nn.MaxPool2d(2),
        nn.AvgPool2d(2, stride=1, padding=0),
        nn.AdaptiveAvgPool2d(1),
        nn.Dropout2d(0.1),
        nn.Flatten(),
        nn.Identity(),
        nn.Linear(2, 4, generator=rng),
        nn.BatchNorm1d(4),
        nn.LayerNorm(4),
        nn.Dropout(0.1),
        nn.Softmax(axis=-1),
        nn.LogSoftmax(axis=-1),
    )
    full.eval()
    target = tmp_path / "all_builtin"
    serialization.save_model(full, target)
    reloaded = serialization.load_model(target)
    reloaded.eval()
    x = tx.randn(2, 1, 6, 6, generator=rng)
    np.testing.assert_array_equal(full(x).numpy(), reloaded(x).numpy())
