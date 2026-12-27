"""Unit tests for Dropout, BatchNorm, LayerNorm, L1/L2, and EarlyStopping."""

from __future__ import annotations

import numpy as np
import pytest

import tensorix as tx
from tensorix import data, losses, nn, optim, training
from tensorix.exceptions import ConfigurationError, ShapeError


@pytest.mark.unit
def test_dropout_and_dropout2d_masks_scaling_and_reproducibility() -> None:
    x = tx.ones(4, 16, dtype=tx.FLOAT64, requires_grad=True)
    d1 = nn.Dropout(p=0.5, generator=tx.create_generator(7))
    d2 = nn.Dropout(p=0.5, generator=tx.create_generator(7))
    y1 = d1(x)
    y2 = d2(x)
    np.testing.assert_array_equal(y1.numpy(), y2.numpy())
    # Inverted dropout outputs are strictly 0 or 1/(1-p)=2.0
    assert set(np.unique(y1.numpy())).issubset({0.0, 2.0})
    y1.sum().backward()
    assert x.grad is not None
    np.testing.assert_array_equal(x.grad.numpy(), y1.numpy())

    d1.eval()
    np.testing.assert_array_equal(d1(x).numpy(), x.numpy())

    # Dropout2d drops entire channels
    img = tx.ones(2, 6, 4, 4, dtype=tx.FLOAT64, requires_grad=True)
    d2d = nn.Dropout2d(p=0.5, generator=tx.create_generator(11))
    out2d = d2d(img)
    channel_stds = out2d.numpy().std(axis=(2, 3))
    np.testing.assert_array_equal(channel_stds, np.zeros((2, 6)))
    out2d.sum().backward()
    assert img.grad is not None
    np.testing.assert_array_equal(img.grad.numpy(), out2d.numpy())

    with pytest.raises(ConfigurationError):
        nn.Dropout(p=1.0)
    with pytest.raises(ShapeError):
        d2d(tx.ones(2, 6))


@pytest.mark.unit
def test_l1_and_l2_penalties_deduplicate_shared_params() -> None:
    p = nn.Parameter([3.0, -4.0], dtype=tx.FLOAT64)
    l1 = nn.l1_penalty([p, p], lambd=0.5)
    l2 = nn.l2_penalty([p, p], lambd=0.5)
    assert l1.item() == pytest.approx(3.5)
    assert l2.item() == pytest.approx(12.5)
    l2.backward()
    assert p.grad is not None
    np.testing.assert_allclose(p.grad.numpy(), [3.0, -4.0])


@pytest.mark.unit
def test_batchnorm_and_layernorm_gradcheck_and_buffers() -> None:
    rng = tx.create_generator(3)
    x1d = tx.randn(4, 3, dtype=tx.FLOAT64, generator=rng)
    bn1 = nn.BatchNorm1d(3, dtype=tx.FLOAT64)
    assert bn1.weight is not None and bn1.bias is not None

    # Running stats update during training
    rm_before = bn1.running_mean.numpy().copy()
    _ = bn1(x1d)
    assert not np.allclose(bn1.running_mean.numpy(), rm_before)
    assert "running_mean" in bn1.state_dict()
    assert "running_var" in bn1.state_dict()

    # Direct analytical gradcheck wrt input, weight, and bias
    bn1_gc = nn.BatchNorm1d(3, dtype=tx.FLOAT64)
    out_gc = bn1_gc(x1d.detach().requires_grad_(True))
    weights = tx.tensor(
        [[1.0, -2.0, 0.5], [0.3, 1.2, -0.7], [-0.4, 0.8, 1.5], [0.9, -0.5, 0.2]],
        dtype=tx.FLOAT64,
    )
    (out_gc * weights).sum().backward()
    assert bn1_gc.weight is not None and bn1_gc.bias is not None
    assert bn1_gc.weight.grad is not None and bn1_gc.bias.grad is not None
    # Verify exact bias & weight gradients analytically
    np.testing.assert_allclose(
        bn1_gc.bias.grad.numpy(), weights.numpy().sum(axis=0), rtol=1e-12
    )
    assert tx.gradcheck(lambda t: nn.BatchNorm1d(3, dtype=tx.FLOAT64)(t).sum(), [x1d])
    assert tx.gradcheck(
        lambda t: (nn.BatchNorm1d(3, dtype=tx.FLOAT64)(t) * weights).sum(), [x1d]
    )
    # Check weight grad against finite-diff formula dL/dw = sum(dy * x_hat)
    x_np = x1d.numpy()
    x_hat_np = (x_np - x_np.mean(axis=0, keepdims=True)) / np.sqrt(
        x_np.var(axis=0, keepdims=True) + bn1_gc.eps
    )
    np.testing.assert_allclose(
        bn1_gc.weight.grad.numpy(),
        (weights.numpy() * x_hat_np).sum(axis=0),
        rtol=1e-12,
    )

    # Eval mode uses frozen running statistics
    bn1.eval()
    rm_eval = bn1.running_mean.numpy().copy()
    ev_out = bn1(x1d)
    np.testing.assert_array_equal(bn1.running_mean.numpy(), rm_eval)
    assert ev_out.shape == (4, 3)

    # Insufficient batch samples rejected in training mode
    bn1.train()
    with pytest.raises(ShapeError, match="at least 2"):
        bn1(tx.randn(1, 3, dtype=tx.FLOAT64))

    # BatchNorm2d
    x2d = tx.randn(2, 3, 2, 2, dtype=tx.FLOAT64, generator=rng)
    bn2 = nn.BatchNorm2d(3, dtype=tx.FLOAT64)
    assert tx.gradcheck(lambda t: bn2(t).sum(), [x2d])

    # LayerNorm
    ln = nn.LayerNorm((3, 2), dtype=tx.FLOAT64)
    xln = tx.randn(2, 3, 2, dtype=tx.FLOAT64, generator=rng)
    assert tx.gradcheck(lambda t: ln(t).sum(), [xln])
    w_ln = tx.randn(2, 3, 2, dtype=tx.FLOAT64, generator=rng)
    assert tx.gradcheck(lambda t: (ln(t) * w_ln).sum(), [xln])
    ln.zero_grad()
    (ln(xln) * w_ln).sum().backward()
    assert ln.weight is not None and ln.bias is not None
    assert ln.weight.grad is not None and ln.bias.grad is not None
    np.testing.assert_allclose(
        ln.bias.grad.numpy(), w_ln.numpy().sum(axis=0), rtol=1e-12
    )


@pytest.mark.unit
def test_early_stopping_restores_best_state() -> None:
    model = nn.Linear(1, 1, dtype=tx.FLOAT64, generator=tx.create_generator(1))
    opt = optim.SGD(model.parameters(), lr=0.01)
    es = training.EarlyStopping(
        monitor="val_loss", mode="min", patience=2, restore_best_weights=True
    )
    trainer = training.Trainer(model, losses.MSELoss(), opt, callbacks=[es])
    _ = trainer

    es.on_train_begin(training.TrainingEvent("train_begin"))
    es.on_epoch_end(
        training.TrainingEvent("epoch_end", epoch=0, metrics={"val_loss": 1.0})
    )
    best_snapshot = model.state_dict()

    # Worsen model weights and report worse val_loss twice -> triggers cancel
    model.weight.set_data(np.array([[99.0]], dtype=np.float64))
    es.on_epoch_end(
        training.TrainingEvent("epoch_end", epoch=1, metrics={"val_loss": 1.2})
    )
    es.on_epoch_end(
        training.TrainingEvent("epoch_end", epoch=2, metrics={"val_loss": 1.3})
    )
    assert es.stopped_epoch == 2
    es.on_train_end(training.TrainingEvent("train_end"))
    for k, v in model.state_dict().items():
        np.testing.assert_array_equal(v, best_snapshot[k])

    # Sanity check unused import
    assert data.TensorDataset is not None


@pytest.mark.unit
def test_norm_affine_false_eval_backward_and_validation() -> None:
    x = tx.randn(4, 3, dtype=tx.FLOAT64, generator=tx.create_generator(2))
    bn = nn.BatchNorm1d(3, affine=False, dtype=tx.FLOAT64)
    assert bn.weight is None and bn.bias is None
    _ = bn(x)
    bn.eval()
    x_req = x.detach().requires_grad_(True)
    bn(x_req).sum().backward()
    assert x_req.grad is not None and np.all(np.isfinite(x_req.grad.numpy()))

    ln = nn.LayerNorm(3, affine=False, dtype=tx.FLOAT64)
    assert ln.weight is None and ln.bias is None
    assert tx.gradcheck(lambda t: ln(t).sum(), [x])

    with pytest.raises(ConfigurationError):
        nn.BatchNorm1d(0)
    with pytest.raises(ConfigurationError):
        nn.BatchNorm1d(3, eps=0.0)
    with pytest.raises(ConfigurationError):
        nn.BatchNorm1d(3, momentum=1.5)
    with pytest.raises(ShapeError):
        bn(tx.randn(4, 5, dtype=tx.FLOAT64))
    with pytest.raises(ShapeError):
        ln(tx.randn(4, 5, dtype=tx.FLOAT64))
    with pytest.raises(ConfigurationError):
        nn.LayerNorm(())
    with pytest.raises(ConfigurationError):
        nn.LayerNorm(3, eps=-1.0)
