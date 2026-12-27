"""Unit tests for all Phase 05 loss functions (forward, backward, stability)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import tensorix as tx
from tensorix import losses
from tensorix.exceptions import (
    ConfigurationError,
    DTypeError,
    NumericalError,
    ShapeError,
)
from tensorix.losses import functional as fn
from tensorix.nn import functional as nn_fn


@pytest.mark.unit
def test_regression_losses_forward_backward_and_reductions() -> None:
    # Smooth inputs away from nondifferentiable point 0 for L1/Huber.
    pred = tx.tensor([1.5, -0.5, 3.2, 0.8], dtype=tx.FLOAT64)
    target = tx.tensor([1.0, 0.5, 1.0, 1.0], dtype=tx.FLOAT64)

    # MSE
    assert losses.MSELoss(reduction="none")(pred, target).shape == (4,)
    assert tx.gradcheck(lambda p: losses.MSELoss(reduction="mean")(p, target), [pred])
    assert tx.gradcheck(lambda p: losses.MSELoss(reduction="sum")(p, target), [pred])
    np.testing.assert_allclose(
        losses.MSELoss()(pred, target).item(),
        np.mean((pred.numpy() - target.numpy()) ** 2),
        rtol=1e-12,
    )

    # L1
    assert tx.gradcheck(lambda p: losses.L1Loss(reduction="mean")(p, target), [pred])
    assert tx.gradcheck(lambda p: losses.L1Loss(reduction="sum")(p, target), [pred])
    np.testing.assert_allclose(
        losses.L1Loss()(pred, target).item(),
        np.mean(np.abs(pred.numpy() - target.numpy())),
        rtol=1e-12,
    )

    # Huber
    assert tx.gradcheck(
        lambda p: losses.HuberLoss(reduction="mean", delta=1.0)(p, target), [pred]
    )
    assert tx.gradcheck(
        lambda p: losses.HuberLoss(reduction="sum", delta=0.5)(p, target), [pred]
    )

    # Empty input behavior
    empty = tx.zeros(0, dtype=tx.FLOAT64)
    assert fn.mse_loss(empty, empty, reduction="none").shape == (0,)
    assert fn.mse_loss(empty, empty, reduction="sum").item() == 0.0
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert np.isnan(fn.mse_loss(empty, empty, reduction="mean").item())


@pytest.mark.unit
def test_bce_and_bce_with_logits_stability_and_gradcheck() -> None:
    probs = tx.tensor([0.2, 0.7, 0.9], dtype=tx.FLOAT64)
    targets = tx.tensor([0.0, 1.0, 1.0], dtype=tx.FLOAT64)

    assert tx.gradcheck(lambda p: losses.BCELoss()(p, targets), [probs])
    assert tx.gradcheck(lambda p: losses.BCELoss(reduction="sum")(p, targets), [probs])

    logits = tx.tensor([-1.5, 0.4, 2.1], dtype=tx.FLOAT64)
    assert tx.gradcheck(lambda x: losses.BCEWithLogitsLoss()(x, targets), [logits])
    assert tx.gradcheck(
        lambda x: losses.BCEWithLogitsLoss(reduction="sum")(x, targets), [logits]
    )

    # Extreme logits remain finite
    extreme = tx.tensor([1000.0, -1000.0], dtype=tx.FLOAT64, requires_grad=True)
    y_ext = tx.tensor([1.0, 0.0], dtype=tx.FLOAT64)
    loss_ext = losses.BCEWithLogitsLoss()(extreme, y_ext)
    assert np.isfinite(loss_ext.item())
    assert loss_ext.item() == pytest.approx(0.0, abs=1e-12)
    loss_ext.backward()
    assert extreme.grad is not None
    assert np.all(np.isfinite(extreme.grad.numpy()))

    # Invalid probability range rejected
    with pytest.raises(NumericalError):
        fn.bce_loss(tx.tensor([-0.1, 0.5]), tx.tensor([0.0, 1.0]))
    with pytest.raises(NumericalError):
        fn.bce_loss(tx.tensor([1.2, 0.5]), tx.tensor([0.0, 1.0]))


@pytest.mark.unit
def test_nll_and_cross_entropy_forward_backward_and_validation() -> None:
    logits = tx.tensor(
        [[2.0, 1.0, -0.5], [-1.0, 0.5, 3.0], [0.2, 0.2, 0.2]],
        dtype=tx.FLOAT64,
    )
    labels = tx.tensor([0, 2, 1], dtype=tx.INT64)

    assert tx.gradcheck(lambda x: losses.CrossEntropyLoss()(x, labels), [logits])
    assert tx.gradcheck(
        lambda x: losses.CrossEntropyLoss(reduction="sum")(x, labels), [logits]
    )
    assert tx.gradcheck(
        lambda lp: losses.NLLLoss()(lp, labels),
        [nn_fn.log_softmax(logits, axis=-1)],
    )

    # 1-D single sample support
    single_logit = tx.tensor([1.0, 2.0, 0.5], dtype=tx.FLOAT64)
    single_label = tx.tensor(1, dtype=tx.INT64)
    assert tx.gradcheck(
        lambda x: losses.CrossEntropyLoss()(x, single_label), [single_logit]
    )

    # Extreme logits stay finite
    extreme = tx.tensor([[1000.0, 999.0, 998.0]], dtype=tx.FLOAT64, requires_grad=True)
    ce_ext = losses.CrossEntropyLoss()(extreme, tx.tensor([0], dtype=tx.INT64))
    assert np.isfinite(ce_ext.item())
    ce_ext.backward()
    assert extreme.grad is not None and np.all(np.isfinite(extreme.grad.numpy()))

    # Validation errors
    with pytest.raises(ConfigurationError):
        losses.MSELoss(reduction="invalid")
    with pytest.raises(ConfigurationError):
        losses.HuberLoss(delta=0.0)
    with pytest.raises(ConfigurationError):
        fn.cross_entropy_loss(logits, tx.tensor([0, 5, 1], dtype=tx.INT64))
    with pytest.raises(DTypeError):
        fn.nll_loss(logits, tx.tensor([0.0, 1.0, 2.0], dtype=tx.FLOAT64))
    with pytest.raises(ShapeError):
        fn.mse_loss(tx.ones(2, 2), tx.ones(2, 3))
    with pytest.raises(ShapeError):
        fn.nll_loss(logits, tx.tensor([0, 1], dtype=tx.INT64))
