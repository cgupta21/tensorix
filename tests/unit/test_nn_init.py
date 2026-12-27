"""Unit tests for deterministic nn.init parameter initializers."""

from __future__ import annotations

import math

import numpy as np
import pytest

import tensorix as tx
from tensorix import nn
from tensorix.exceptions import ConfigurationError, DTypeError, ShapeError


@pytest.mark.unit
def test_constant_and_deterministic_initializers() -> None:
    p = nn.Parameter(np.empty((16, 8), dtype=np.float32))
    orig_id = id(p)

    nn.init.zeros_(p)
    assert id(p) == orig_id
    assert p.grad_fn is None
    np.testing.assert_array_equal(p.numpy(), 0.0)

    nn.init.ones_(p)
    np.testing.assert_array_equal(p.numpy(), 1.0)

    nn.init.constant_(p, 3.5)
    np.testing.assert_array_equal(p.numpy(), 3.5)

    p1 = nn.Parameter(np.empty((32, 16), dtype=np.float64))
    p2 = nn.Parameter(np.empty((32, 16), dtype=np.float64))

    for fn_call in (
        lambda param, g: nn.init.uniform_(param, -2.0, 2.0, generator=g),
        lambda param, g: nn.init.normal_(param, 1.0, 0.5, generator=g),
        lambda param, g: nn.init.xavier_uniform_(param, gain=1.0, generator=g),
        lambda param, g: nn.init.xavier_normal_(param, gain=1.0, generator=g),
        lambda param, g: nn.init.kaiming_uniform_(param, generator=g),
        lambda param, g: nn.init.kaiming_normal_(param, mode="fan_out", generator=g),
    ):
        fn_call(p1, tx.create_generator(77))
        fn_call(p2, tx.create_generator(77))
        np.testing.assert_array_equal(p1.numpy(), p2.numpy())
        assert p1.grad_fn is None


@pytest.mark.unit
def test_init_gain_and_validation_errors() -> None:
    assert nn.init.calculate_gain("linear") == pytest.approx(1.0)
    assert nn.init.calculate_gain("sigmoid") == pytest.approx(1.0)
    assert nn.init.calculate_gain("tanh") == pytest.approx(5.0 / 3.0)
    assert nn.init.calculate_gain("relu") == pytest.approx(math.sqrt(2.0))
    assert nn.init.calculate_gain("leaky_relu", 0.2) == pytest.approx(
        math.sqrt(2.0 / 1.04)
    )

    p_1d = nn.Parameter([1.0, 2.0, 3.0])
    with pytest.raises(ShapeError):
        nn.init.xavier_uniform_(p_1d)
    with pytest.raises(ConfigurationError):
        nn.init.uniform_(p_1d, 2.0, 1.0)
    with pytest.raises(ConfigurationError):
        nn.init.normal_(p_1d, 0.0, -1.0)
    with pytest.raises(ConfigurationError):
        nn.init.kaiming_uniform_(nn.Parameter(np.zeros((2, 2))), mode="invalid")
    with pytest.raises(DTypeError):
        nn.init.zeros_(tx.tensor([1.0, 2.0]))  # type: ignore[arg-type]
