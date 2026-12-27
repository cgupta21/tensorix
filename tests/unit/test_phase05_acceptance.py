"""Targeted Phase 06 acceptance checks for Phase 05 losses and optimizers."""

from __future__ import annotations

import math

import numpy as np
import pytest

import tensorix as tx
from tensorix import losses, nn, optim
from tensorix.exceptions import ConfigurationError


@pytest.mark.unit
def test_multistep_rmsprop_adagrad_and_sgd_momentum_reference() -> None:
    grads = [np.array([0.5, -0.3]), np.array([-0.2, 0.7]), np.array([0.1, -0.4])]
    init_vals = [1.5, -0.5]

    # RMSprop without momentum (3 steps)
    p_rms = nn.Parameter(init_vals, dtype=tx.FLOAT64)
    opt_rms = optim.RMSprop([p_rms], lr=0.05, alpha=0.9, eps=1e-8)
    ref_p = np.array(init_vals, dtype=np.float64)
    sq_avg = np.zeros(2, dtype=np.float64)
    for g in grads:
        p_rms._grad = tx.tensor(g, dtype=tx.FLOAT64)
        opt_rms.step()
        sq_avg = 0.9 * sq_avg + 0.1 * (g * g)
        ref_p = ref_p - 0.05 * g / (np.sqrt(sq_avg) + 1e-8)
        np.testing.assert_allclose(p_rms.numpy(), ref_p, rtol=1e-12)

    # Adagrad (3 steps)
    p_ada = nn.Parameter(init_vals, dtype=tx.FLOAT64)
    opt_ada = optim.Adagrad([p_ada], lr=0.1, eps=1e-10)
    ref_a = np.array(init_vals, dtype=np.float64)
    sum_sq = np.zeros(2, dtype=np.float64)
    for g in grads:
        p_ada._grad = tx.tensor(g, dtype=tx.FLOAT64)
        opt_ada.step()
        sum_sq = sum_sq + g * g
        ref_a = ref_a - 0.1 * g / (np.sqrt(sum_sq) + 1e-10)
        np.testing.assert_allclose(p_ada.numpy(), ref_a, rtol=1e-12)

    # SGD with momentum + coupled weight decay (3 steps)
    p_sgd = nn.Parameter(init_vals, dtype=tx.FLOAT64)
    opt_sgd = optim.SGD([p_sgd], lr=0.1, momentum=0.8, weight_decay=0.2)
    ref_s = np.array(init_vals, dtype=np.float64)
    buf: np.ndarray | None = None
    for g in grads:
        p_sgd._grad = tx.tensor(g, dtype=tx.FLOAT64)
        opt_sgd.step()
        g_wd = g + 0.2 * ref_s
        buf = g_wd.copy() if buf is None else 0.8 * buf + g_wd
        ref_s = ref_s - 0.1 * buf
        np.testing.assert_allclose(p_sgd.numpy(), ref_s, rtol=1e-12)


@pytest.mark.unit
def test_extreme_logit_cross_entropy_grad_sum_is_zero() -> None:
    logits = tx.tensor(
        [[1000.0, 999.0, 998.0], [-1000.0, -999.5, -1001.0]],
        dtype=tx.FLOAT64,
        requires_grad=True,
    )
    labels = tx.tensor([0, 1], dtype=tx.INT64)
    loss = losses.CrossEntropyLoss()(logits, labels)
    loss.backward()
    assert logits.grad is not None
    assert np.all(np.isfinite(logits.grad.numpy()))
    # Gradient of CE wrt logits sums to 0 across classes per sample.
    np.testing.assert_allclose(logits.grad.numpy().sum(axis=1), [0.0, 0.0], atol=1e-12)


@pytest.mark.unit
def test_clip_grad_norm_inf_and_nonfinite_return() -> None:
    p = nn.Parameter([1.0, 2.0, 3.0], dtype=tx.FLOAT64)
    p._grad = tx.tensor([-4.0, 2.0, 1.0], dtype=tx.FLOAT64)
    orig = optim.clip_grad_norm_([p], max_norm=2.0, norm_type=float("inf"))
    assert orig == pytest.approx(4.0)
    assert p.grad is not None
    assert np.max(np.abs(p.grad.numpy())) <= 2.0

    # Non-finite norm returned without raising when error_if_nonfinite=False
    p._grad = tx.tensor([float("inf"), 1.0, 0.0], dtype=tx.FLOAT64)
    norm_val = optim.clip_grad_norm_([p], max_norm=1.0, error_if_nonfinite=False)
    assert math.isinf(norm_val)


@pytest.mark.unit
def test_optimizer_load_state_dict_rejects_mismatched_groups() -> None:
    p1 = nn.Parameter([1.0], dtype=tx.FLOAT64)
    p2 = nn.Parameter([2.0], dtype=tx.FLOAT64)
    opt_a = optim.Adam([{"params": [p1]}, {"params": [p2]}], lr=0.01)
    opt_b = optim.Adam([p1, p2], lr=0.01)
    with pytest.raises(ConfigurationError, match="param groups"):
        opt_b.load_state_dict(opt_a.state_dict())
