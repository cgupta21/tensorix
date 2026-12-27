"""Integration tests: pickle-free checkpoints and deterministic resume."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import tensorix as tx
from tensorix import data, losses, nn, optim, serialization, training
from tensorix.exceptions import SerializationError


def _make_task() -> tuple[data.TensorDataset, tx.Tensor, tx.Tensor]:
    rng = tx.create_generator(50)
    x = tx.randn(24, 3, dtype=tx.FLOAT64, generator=rng)
    y = (x @ tx.tensor([[1.5], [-0.5], [2.0]], dtype=tx.FLOAT64)) + 0.3
    return data.TensorDataset(x, y), x, y


@pytest.mark.integration
def test_checkpoint_deterministic_resume_matches_uninterrupted(tmp_path: Path) -> None:
    ds, _, _ = _make_task()

    # Run 1: uninterrupted 4 epochs
    tx.set_seed(123)
    m_full = nn.Linear(3, 1, dtype=tx.FLOAT64, generator=tx.create_generator(7))
    opt_full = optim.Adam(m_full.parameters(), lr=0.05)
    sched_full = optim.StepLR(opt_full, step_size=2, gamma=0.5)
    loader_full = data.DataLoader(ds, batch_size=8, shuffle=True, seed=99)
    tr_full = training.Trainer(m_full, losses.MSELoss(), opt_full, scheduler=sched_full)
    tr_full.fit(loader_full, epochs=4)

    # Run 2: 2 epochs -> save checkpoint -> fresh objects -> load -> 2 more epochs
    tx.set_seed(123)
    m_a = nn.Linear(3, 1, dtype=tx.FLOAT64, generator=tx.create_generator(7))
    opt_a = optim.Adam(m_a.parameters(), lr=0.05)
    sched_a = optim.StepLR(opt_a, step_size=2, gamma=0.5)
    loader_a = data.DataLoader(ds, batch_size=8, shuffle=True, seed=99)
    tr_a = training.Trainer(m_a, losses.MSELoss(), opt_a, scheduler=sched_a)
    res_a = tr_a.fit(loader_a, epochs=2)

    ckpt_dir = tmp_path / "ckpt_ep2"
    serialization.save_checkpoint(
        ckpt_dir,
        model=m_a,
        optimizer=opt_a,
        scheduler=sched_a,
        dataloader=loader_a,
        completed_epoch=res_a["completed_epoch"],
        history=res_a["history"],
    )

    m_b = nn.Linear(3, 1, dtype=tx.FLOAT64, generator=tx.create_generator(999))
    opt_b = optim.Adam(m_b.parameters(), lr=0.999)
    sched_b = optim.StepLR(opt_b, step_size=2, gamma=0.5)
    loader_b = data.DataLoader(ds, batch_size=8, shuffle=True, seed=0)
    meta = serialization.load_checkpoint(
        ckpt_dir,
        model=m_b,
        optimizer=opt_b,
        scheduler=sched_b,
        dataloader=loader_b,
    )
    assert meta["completed_epoch"] == 2
    tr_b = training.Trainer(m_b, losses.MSELoss(), opt_b, scheduler=sched_b)
    tr_b.fit(loader_b, epochs=4, start_epoch=meta["completed_epoch"])

    for k, v in m_full.state_dict().items():
        np.testing.assert_allclose(m_b.state_dict()[k], v, rtol=1e-13, atol=1e-13)


@pytest.mark.integration
def test_malformed_checkpoint_rejected_without_partial_mutation(tmp_path: Path) -> None:
    m = nn.Linear(3, 1, dtype=tx.FLOAT64, generator=tx.create_generator(1))
    opt = optim.SGD(m.parameters(), lr=0.1)
    ckpt = tmp_path / "bad_ckpt"
    serialization.save_checkpoint(ckpt, model=m, optimizer=opt, completed_epoch=1)

    meta_path = ckpt / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["schema_version"] = 999
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    before = m.state_dict()
    with pytest.raises(SerializationError, match="schema"):
        serialization.load_checkpoint(ckpt, model=m, optimizer=opt)
    for k, v in m.state_dict().items():
        np.testing.assert_array_equal(v, before[k])
