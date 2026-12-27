"""Unit tests for dense, utility, and activation layers."""

from __future__ import annotations

import numpy as np
import pytest

import tensorix as tx
from tensorix import nn
from tensorix.exceptions import ConfigurationError, DTypeError, ShapeError
from tensorix.nn import functional as fn


@pytest.mark.unit
def test_linear_forward_backward_and_batched_inputs() -> None:
    rng = tx.create_generator(5)
    layer = nn.Linear(4, 3, bias=True, dtype=tx.FLOAT64, generator=rng)
    x = tx.randn(2, 5, 4, dtype=tx.FLOAT64, generator=rng)

    out = layer(x)
    assert out.shape == (2, 5, 3)

    # Independent NumPy reference check
    expected = x.numpy() @ layer.weight.numpy().T + layer.bias.numpy()  # type: ignore[union-attr]
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-12, atol=1e-12)

    # Finite-difference gradcheck wrt input, weight, and bias
    assert layer.bias is not None
    assert tx.gradcheck(lambda inp: layer(inp).sum(), [x])
    assert tx.gradcheck(
        lambda inp, w, b: (inp @ w.transpose() + b).sum(),
        [x, layer.weight, layer.bias],
    )

    with pytest.raises(ShapeError):
        layer(tx.tensor(1.0, dtype=tx.FLOAT64))
    with pytest.raises(ShapeError):
        layer(tx.randn(2, 99, dtype=tx.FLOAT64))

    no_bias = nn.Linear(4, 2, bias=False)
    assert no_bias.bias is None
    assert no_bias(tx.randn(3, 4)).shape == (3, 2)


@pytest.mark.unit
def test_flatten_and_identity() -> None:
    x = tx.randn(2, 3, 4, generator=tx.create_generator(9))
    assert nn.Flatten()(x).shape == (2, 12)
    assert nn.Flatten(start_dim=0)(x).shape == (24,)
    assert nn.Identity()(x).shape == (2, 3, 4)
    with pytest.raises(ShapeError):
        nn.Flatten(start_dim=2, end_dim=1)(x)


@pytest.mark.unit
def test_activations_forward_backward_gradcheck() -> None:
    # Smooth inputs away from nondifferentiable point 0 for ReLU/LeakyReLU.
    x = tx.tensor([[-1.5, -0.4, 0.3, 1.2], [0.7, -2.0, 1.8, -0.6]], dtype=tx.FLOAT64)

    assert tx.gradcheck(lambda t: nn.ReLU()(t).sum(), [x])
    assert tx.gradcheck(lambda t: nn.LeakyReLU(0.2)(t).sum(), [x])
    assert tx.gradcheck(lambda t: nn.Sigmoid()(t).sum(), [x])
    assert tx.gradcheck(lambda t: nn.Tanh()(t).sum(), [x])
    assert tx.gradcheck(lambda t: nn.GELU()(t).sum(), [x])

    # Weighted sum so softmax/log_softmax gradient is non-trivial.
    weights = tx.tensor(
        [[1.0, -2.0, 0.5, 3.0], [-1.0, 2.0, 0.3, -0.5]], dtype=tx.FLOAT64
    )
    assert tx.gradcheck(lambda t: (nn.Softmax(axis=-1)(t) * weights).sum(), [x])
    assert tx.gradcheck(lambda t: (nn.LogSoftmax(axis=-1)(t) * weights).sum(), [x])

    # Documented subgradient conventions at x == 0.
    zero = tx.tensor([0.0], dtype=tx.FLOAT64, requires_grad=True)
    fn.relu(zero).backward()
    assert zero.grad is not None and zero.grad.item() == 0.0

    zero2 = tx.tensor([0.0], dtype=tx.FLOAT64, requires_grad=True)
    fn.leaky_relu(zero2, negative_slope=0.1).backward()
    assert zero2.grad is not None and zero2.grad.item() == pytest.approx(0.1)

    with pytest.raises(ConfigurationError):
        nn.GELU(approximate="none")
    with pytest.raises(DTypeError):
        fn.relu(tx.tensor([1, 2], dtype=tx.INT64))


@pytest.mark.unit
def test_sigmoid_softmax_log_softmax_extreme_logit_stability() -> None:
    extreme = tx.tensor(
        [[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1001.0]], dtype=tx.FLOAT64
    )
    sig = fn.sigmoid(extreme)
    assert np.all(np.isfinite(sig.numpy()))
    np.testing.assert_allclose(sig.numpy()[0], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(sig.numpy()[1], [0.0, 0.0, 0.0])

    sm = fn.softmax(extreme, axis=-1)
    assert np.all(np.isfinite(sm.numpy()))
    np.testing.assert_allclose(sm.numpy().sum(axis=-1), [1.0, 1.0], rtol=1e-12)

    lsm = fn.log_softmax(extreme, axis=-1)
    assert np.all(np.isfinite(lsm.numpy()))
    np.testing.assert_allclose(np.exp(lsm.numpy()), sm.numpy(), rtol=1e-12, atol=1e-12)
