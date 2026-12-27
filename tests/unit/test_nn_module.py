"""Unit tests for nn.Module, nn.Parameter, containers, and state dicts."""

from __future__ import annotations

import numpy as np
import pytest

import tensorix as tx
from tensorix import nn
from tensorix.exceptions import (
    AutogradError,
    ConfigurationError,
    DTypeError,
    ShapeError,
)


@pytest.mark.unit
def test_parameter_validation_and_safe_set_data() -> None:
    p = nn.Parameter([1.0, 2.0, 3.0], dtype=tx.FLOAT64)
    assert p.is_leaf is True
    assert p.requires_grad is True
    assert "Parameter(" in repr(p)

    orig_id = id(p)
    p.set_data(np.array([4.0, 5.0, 6.0], dtype=np.float64))
    assert id(p) == orig_id
    assert p.tolist() == [4.0, 5.0, 6.0]
    assert p.grad_fn is None

    with pytest.raises(DTypeError):
        nn.Parameter([1, 2], dtype=tx.INT64)
    with pytest.raises(ShapeError):
        p.set_data(np.zeros((2, 2), dtype=np.float64))
    with pytest.raises(DTypeError):
        p.set_data(np.zeros((3,), dtype=np.float32))
    with pytest.raises(AutogradError):
        # Calling set_data on non-leaf-like tensor fails cleanly.
        fake = nn.Parameter([1.0], dtype=tx.FLOAT64)
        fake._grad_fn = (fake * 2.0).grad_fn
        fake.set_data(np.array([2.0], dtype=np.float64))


@pytest.mark.unit
def test_module_registration_shared_params_and_cycles() -> None:
    class TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter([[1.0, 2.0], [3.0, 4.0]])
            self.w_shared = self.w  # shared reference
            self.plain = tx.tensor([9.0, 9.0])  # ordinary Tensor: NOT registered
            self.layer = nn.Linear(2, 3)

        def forward(self, x: tx.Tensor) -> tx.Tensor:
            return self.layer(x @ self.w)

    net = TinyNet()
    names = [n for n, _ in net.named_parameters()]
    assert names == ["w", "layer.weight", "layer.bias"]
    assert "plain" not in names
    assert "w_shared" not in names
    assert net.count_parameters() == 4 + 6 + 3

    # Reassigning and deleting updates registration cleanly.
    net.w_shared = None
    assert "w" in [n for n, _ in net.named_parameters()]
    net.extra_mod = nn.Identity()
    assert "extra_mod" in dict(net.named_children())
    net.extra_mod = 42
    assert "extra_mod" not in dict(net.named_children())
    del net.layer
    assert "layer" not in dict(net.named_children())

    # Cyclic registration is rejected.
    with pytest.raises(ConfigurationError, match="Cyclic"):
        net.self_loop = net


@pytest.mark.unit
def test_train_eval_zero_grad_and_containers() -> None:
    seq = nn.Sequential(
        nn.Linear(2, 4, generator=tx.create_generator(1)),
        nn.ReLU(),
        nn.Linear(4, 1, generator=tx.create_generator(2)),
    )
    assert len(seq) == 3
    assert isinstance(seq[0], nn.Linear)
    assert isinstance(seq[:2], nn.Sequential)
    assert "Sequential(" in repr(seq)

    seq.eval()
    assert all(not m.training for m in seq.modules())
    seq.train()
    assert all(m.training for m in seq.modules())

    x = tx.randn(3, 2, generator=tx.create_generator(3))
    seq(x).sum().backward()
    assert any(p.grad is not None for p in seq.parameters())
    seq.zero_grad()
    assert all(p.grad is None for p in seq.parameters())

    ml = nn.ModuleList([nn.Identity(), nn.ReLU()])
    assert len(ml) == 2
    ml[1] = nn.Tanh()
    assert isinstance(ml[1], nn.Tanh)
    with pytest.raises(NotImplementedError):
        ml(x)

    pl = nn.ParameterList([nn.Parameter([1.0]), nn.Parameter([2.0])])
    assert len(pl) == 2
    pl[0] = nn.Parameter([3.0])
    assert pl[0].item() == pytest.approx(3.0)
    with pytest.raises(NotImplementedError):
        pl(x)


@pytest.mark.unit
def test_state_dict_round_trip_and_atomic_failure() -> None:
    rng_a = tx.create_generator(10)
    rng_b = tx.create_generator(20)
    src = nn.Sequential(
        nn.Linear(3, 4, generator=rng_a),
        nn.Tanh(),
        nn.Linear(4, 2, generator=rng_a),
    )
    dst = nn.Sequential(
        nn.Linear(3, 4, generator=rng_b),
        nn.Tanh(),
        nn.Linear(4, 2, generator=rng_b),
    )

    state = src.state_dict()
    # Mutation isolation: mutating exported state does not affect src.
    first_key = next(iter(state))
    original_copy = state[first_key].copy()
    state[first_key][:] = 999.0
    np.testing.assert_array_equal(src.state_dict()[first_key], original_copy)

    # Atomic failure on bad shape: NO parameter in dst is modified.
    dst_before = dst.state_dict()
    bad_state = src.state_dict()
    bad_state["2.bias"] = np.zeros((99,), dtype=np.float32)
    with pytest.raises(ShapeError):
        dst.load_state_dict(bad_state, strict=True)
    for k, v in dst.state_dict().items():
        np.testing.assert_array_equal(v, dst_before[k])

    # Missing / unexpected keys rejected when strict=True.
    missing_state = src.state_dict()
    missing_state.pop("0.bias")
    with pytest.raises(ConfigurationError, match="missing"):
        dst.load_state_dict(missing_state, strict=True)

    missing, unexpected = dst.load_state_dict(missing_state, strict=False)
    assert missing == ["0.bias"]
    assert unexpected == []

    # Exact round-trip succeeds.
    dst.load_state_dict(src.state_dict(), strict=True)
    for k, v in src.state_dict().items():
        np.testing.assert_array_equal(dst.state_dict()[k], v)
