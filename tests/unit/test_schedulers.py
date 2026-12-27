"""Unit tests for learning rate schedulers and state restoration."""

from __future__ import annotations

import math

import pytest

import tensorix as tx
from tensorix import nn, optim
from tensorix.exceptions import ConfigurationError


@pytest.mark.unit
def test_step_exponential_and_cosine_schedulers() -> None:
    p = nn.Parameter([1.0], dtype=tx.FLOAT64)

    opt_s = optim.SGD([p], lr=0.1)
    sched_s = optim.StepLR(opt_s, step_size=2, gamma=0.5)
    lrs = []
    for _ in range(5):
        sched_s.step()
        lrs.append(opt_s.param_groups[0]["lr"])
    assert lrs == pytest.approx([0.1, 0.1, 0.05, 0.05, 0.025])

    opt_e = optim.SGD([p], lr=1.0)
    sched_e = optim.ExponentialLR(opt_e, gamma=0.5)
    sched_e.step()
    sched_e.step()
    assert opt_e.param_groups[0]["lr"] == pytest.approx(0.5)

    opt_c = optim.SGD([p], lr=1.0)
    sched_c = optim.CosineAnnealingLR(opt_c, t_max=4, eta_min=0.0)
    for _ in range(3):
        sched_c.step()
    expected = 0.5 * (1.0 + math.cos(math.pi * 2 / 4))
    assert opt_c.param_groups[0]["lr"] == pytest.approx(expected)

    # State round-trip
    saved = sched_c.state_dict()
    sched_c2 = optim.CosineAnnealingLR(optim.SGD([p], lr=9.0), t_max=4, eta_min=0.0)
    sched_c2.load_state_dict(saved)
    assert sched_c2.get_last_lr() == sched_c.get_last_lr()

    with pytest.raises(ConfigurationError):
        optim.StepLR(opt_s, step_size=0)
    with pytest.raises(ConfigurationError):
        optim.CosineAnnealingLR(opt_s, t_max=0)
