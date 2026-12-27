"""Unit tests for Phase 05 optimizers, state restoration, and grad clipping."""

from __future__ import annotations

import numpy as np
import pytest

import tensorix as tx
from tensorix import nn, optim
from tensorix.exceptions import ConfigurationError, NumericalError, ShapeError


def _make_param(values: list[float]) -> nn.Parameter:
    return nn.Parameter(values, dtype=tx.FLOAT64)


def _set_grad(param: nn.Parameter, values: list[float]) -> None:
    param._grad = tx.tensor(values, dtype=tx.FLOAT64)


@pytest.mark.unit
def test_sgd_momentum_nesterov_reference() -> None:
    # Vanilla SGD with coupled weight decay
    p = _make_param([2.0, -3.0])
    pid = id(p)
    opt = optim.SGD([p], lr=0.1, weight_decay=0.5)
    _set_grad(p, [1.0, -2.0])
    opt.step()
    assert id(p) == pid
    assert p.grad_fn is None
    g_wd = np.array([1.0, -2.0]) + 0.5 * np.array([2.0, -3.0])
    np.testing.assert_allclose(p.numpy(), np.array([2.0, -3.0]) - 0.1 * g_wd)

    # Momentum + Nesterov across 2 steps
    pn = _make_param([1.0, 2.0])
    opt_n = optim.SGD([pn], lr=0.1, momentum=0.9, nesterov=True)
    grads = [np.array([0.5, -1.0]), np.array([-0.2, 0.4])]
    ref_p = np.array([1.0, 2.0])
    buf = None
    for g in grads:
        _set_grad(pn, g.tolist())
        opt_n.step()
        buf = g.copy() if buf is None else 0.9 * buf + g
        ref_p = ref_p - 0.1 * (g + 0.9 * buf)
        np.testing.assert_allclose(pn.numpy(), ref_p, rtol=1e-12)


@pytest.mark.unit
def test_adam_bias_correction_and_adamw_decoupled_decay() -> None:
    p_adam = _make_param([1.0, -2.0])
    p_adamw = _make_param([1.0, -2.0])
    lr, b1, b2, eps, wd = 0.05, 0.9, 0.999, 1e-8, 0.1
    opt_adam = optim.Adam([p_adam], lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
    opt_adamw = optim.AdamW([p_adamw], lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)

    g_seq = [np.array([0.3, -0.7]), np.array([-0.1, 0.5]), np.array([0.2, 0.4])]
    ref_a = np.array([1.0, -2.0])
    ref_w = np.array([1.0, -2.0])
    ma = np.zeros(2)
    va = np.zeros(2)
    mw = np.zeros(2)
    vw = np.zeros(2)

    for t, g in enumerate(g_seq, start=1):
        _set_grad(p_adam, g.tolist())
        _set_grad(p_adamw, g.tolist())
        opt_adam.step()
        opt_adamw.step()

        # Coupled L2 Adam reference
        ga = g + wd * ref_a
        ma = b1 * ma + (1 - b1) * ga
        va = b2 * va + (1 - b2) * (ga * ga)
        ref_a = ref_a - lr * (ma / (1 - b1**t)) / (np.sqrt(va / (1 - b2**t)) + eps)
        np.testing.assert_allclose(p_adam.numpy(), ref_a, rtol=1e-12)

        # Decoupled AdamW reference
        ref_w = ref_w * (1 - lr * wd)
        mw = b1 * mw + (1 - b1) * g
        vw = b2 * vw + (1 - b2) * (g * g)
        ref_w = ref_w - lr * (mw / (1 - b1**t)) / (np.sqrt(vw / (1 - b2**t)) + eps)
        np.testing.assert_allclose(p_adamw.numpy(), ref_w, rtol=1e-12)

    # Confirm Adam and AdamW diverge when weight_decay > 0.
    assert not np.allclose(p_adam.numpy(), p_adamw.numpy())


@pytest.mark.unit
def test_rmsprop_and_adagrad_reference() -> None:
    p_rms = _make_param([1.0, -1.0])
    opt_rms = optim.RMSprop([p_rms], lr=0.05, alpha=0.9, eps=1e-8, momentum=0.5)
    g = np.array([0.4, -0.8])
    _set_grad(p_rms, g.tolist())
    opt_rms.step()
    sq = 0.1 * (g * g)
    buf = g / (np.sqrt(sq) + 1e-8)
    np.testing.assert_allclose(p_rms.numpy(), np.array([1.0, -1.0]) - 0.05 * buf)

    p_ada = _make_param([1.0, -1.0])
    opt_ada = optim.Adagrad([p_ada], lr=0.1, eps=1e-10)
    _set_grad(p_ada, g.tolist())
    opt_ada.step()
    ref = np.array([1.0, -1.0]) - 0.1 * g / (np.sqrt(g * g) + 1e-10)
    np.testing.assert_allclose(p_ada.numpy(), ref, rtol=1e-12)


@pytest.mark.unit
def test_param_groups_missing_grads_and_retained_graph_safety() -> None:
    p1 = _make_param([1.0, 2.0])
    p2 = _make_param([3.0, 4.0])
    opt = optim.SGD([{"params": [p1], "lr": 0.1}, {"params": [p2], "lr": 0.5}])

    # Only p1 gets a gradient; p2 should remain unchanged.
    loss = (p1 * p1).sum()
    loss.backward(retain_graph=True)
    opt.step()
    np.testing.assert_allclose(p1.numpy(), [0.8, 1.6])
    np.testing.assert_allclose(p2.numpy(), [3.0, 4.0])

    # Calling backward again on the retained graph must NOT be corrupted by step().
    p1.zero_grad()
    loss.backward(retain_graph=False)
    assert p1.grad is not None
    # Saved forward value was [1.0, 2.0], so gradient is still [2.0, 4.0].
    np.testing.assert_allclose(p1.grad.numpy(), [2.0, 4.0])

    # Validation errors
    with pytest.raises(ConfigurationError, match="Duplicate"):
        optim.SGD([p1, p1], lr=0.1)
    with pytest.raises(ConfigurationError, match="Nesterov"):
        optim.SGD([p1], lr=0.1, momentum=0.0, nesterov=True)
    with pytest.raises(ConfigurationError, match="lr"):
        optim.Adam([p1], lr=-0.1)


@pytest.mark.unit
def test_optimizer_state_dict_round_trip_and_resume_equivalence() -> None:
    p_cont = _make_param([1.0, -2.0])
    p_res = _make_param([1.0, -2.0])
    opt_cont = optim.Adam([p_cont], lr=0.05)
    opt_res = optim.Adam([p_res], lr=0.05)

    g1 = [0.4, -0.2]
    g2 = [-0.3, 0.7]
    _set_grad(p_cont, g1)
    _set_grad(p_res, g1)
    opt_cont.step()
    opt_res.step()

    # Snapshot state and mutate exported copy to verify isolation.
    saved = opt_res.state_dict()
    saved_copy = opt_res.state_dict()
    saved_copy["state"][0]["exp_avg"][:] = 999.0

    # Rebuild fresh optimizer and restore state.
    opt_new = optim.Adam([p_res], lr=0.999)
    opt_new.load_state_dict(saved)
    assert opt_new.param_groups[0]["lr"] == 0.05

    # Step both and assert exact equivalence.
    _set_grad(p_cont, g2)
    _set_grad(p_res, g2)
    opt_cont.step()
    opt_new.step()
    np.testing.assert_allclose(p_res.numpy(), p_cont.numpy(), rtol=1e-14)

    # Bad state shape fails atomically.
    bad = opt_new.state_dict()
    bad["state"][0]["exp_avg"] = np.zeros((5,), dtype=np.float64)
    with pytest.raises(ShapeError):
        opt_new.load_state_dict(bad)


@pytest.mark.unit
def test_gradient_clipping_norm_value_and_deduplication() -> None:
    p1 = _make_param([1.0, 2.0])
    p2 = _make_param([3.0, 4.0])
    _set_grad(p1, [3.0, 4.0])  # norm 5
    _set_grad(p2, [0.0, 12.0])  # norm 12 => total L2 norm = 13

    # Shared duplicate parameter [p1, p1, p2] must NOT double-count p1.
    orig_norm = optim.clip_grad_norm_([p1, p1, p2], max_norm=6.5)
    assert orig_norm == pytest.approx(13.0)
    new_norm = np.sqrt(
        float(np.sum(p1.grad.numpy() ** 2) + np.sum(p2.grad.numpy() ** 2))  # type: ignore[union-attr]
    )
    assert new_norm <= 6.5

    # Value clipping
    _set_grad(p1, [-5.0, 5.0])
    optim.clip_grad_value_([p1, p1], clip_value=1.5)
    assert p1.grad is not None
    np.testing.assert_allclose(p1.grad.numpy(), [-1.5, 1.5])

    # Non-finite gradient detection
    _set_grad(p1, [float("nan"), 1.0])
    with pytest.raises(NumericalError):
        optim.clip_grad_norm_([p1], max_norm=1.0, error_if_nonfinite=True)
