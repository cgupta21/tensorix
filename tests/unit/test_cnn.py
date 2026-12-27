"""Unit tests for Conv2d, pooling layers, and vision inspection utilities."""

from __future__ import annotations

import numpy as np
import pytest

import tensorix as tx
from tensorix import nn
from tensorix.exceptions import ConfigurationError, DTypeError, ShapeError


def _ref_conv2d(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None,
    stride: tuple[int, int],
    padding: tuple[int, int],
) -> np.ndarray:
    """Independent naive nested-loop NCHW Conv2d reference."""
    n, _, h_in, w_in = x.shape
    c_out, _, k_h, k_w = w.shape
    s_h, s_w = stride
    p_h, p_w = padding
    h_out = (h_in + 2 * p_h - k_h) // s_h + 1
    w_out = (w_in + 2 * p_w - k_w) // s_w + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)), mode="constant")
    out = np.zeros((n, c_out, h_out, w_out), dtype=x.dtype)
    for ni in range(n):
        for co in range(c_out):
            for oh in range(h_out):
                for ow in range(w_out):
                    patch = x_pad[
                        ni,
                        :,
                        oh * s_h : oh * s_h + k_h,
                        ow * s_w : ow * s_w + k_w,
                    ]
                    val = float(np.sum(patch * w[co]))
                    if b is not None:
                        val += float(b[co])
                    out[ni, co, oh, ow] = val
    return out


@pytest.mark.unit
def test_conv2d_reference_parity_and_gradcheck() -> None:
    rng = tx.create_generator(11)
    x = tx.randn(3, 2, 6, 7, dtype=tx.FLOAT64, generator=rng)
    w = tx.randn(4, 2, 2, 3, dtype=tx.FLOAT64, generator=rng)  # rectangular kernel
    b = tx.randn(4, dtype=tx.FLOAT64, generator=rng)

    out = nn.conv2d(x, w, b, stride=(2, 1), padding=(1, 1))
    ref = _ref_conv2d(x.numpy(), w.numpy(), b.numpy(), stride=(2, 1), padding=(1, 1))
    np.testing.assert_allclose(out.numpy(), ref, rtol=1e-12, atol=1e-12)

    # Gradcheck wrt input, weight, and bias (overlapping windows + padding + chunking)
    assert tx.gradcheck(
        lambda xi, wi, bi: nn.conv2d(
            xi, wi, bi, stride=(1, 1), padding=(1, 1), memory_budget_bytes=64
        ).sum(),
        [x, w, b],
    )
    # Without bias
    assert tx.gradcheck(
        lambda xi, wi: nn.conv2d(xi, wi, None, stride=(2, 2), padding=0).sum(),
        [x, w],
    )


@pytest.mark.unit
def test_conv2d_validation_rejects_unsupported_configs() -> None:
    x = tx.randn(2, 3, 5, 5)
    w = tx.randn(4, 3, 3, 3)

    with pytest.raises(ConfigurationError, match="Grouped"):
        nn.conv2d(x, w, groups=2)
    with pytest.raises(ConfigurationError, match="Dilated"):
        nn.conv2d(x, w, dilation=2)
    with pytest.raises(ConfigurationError, match="Grouped"):
        nn.Conv2d(3, 4, 3, groups=2)
    with pytest.raises(ConfigurationError, match="Dilated"):
        nn.Conv2d(3, 4, 3, dilation=2)
    with pytest.raises(ShapeError):
        nn.conv2d(tx.randn(3, 5, 5), w)
    with pytest.raises(ShapeError):
        nn.conv2d(x, tx.randn(4, 2, 3, 3))
    with pytest.raises(ShapeError):
        nn.conv2d(x, w, bias=tx.randn(5))
    with pytest.raises(ShapeError):
        nn.conv2d(tx.randn(1, 3, 2, 2), w, stride=1, padding=0)
    with pytest.raises(DTypeError):
        nn.conv2d(tx.ones(1, 3, 5, 5, dtype=tx.INT64), w)


@pytest.mark.unit
def test_pooling_forward_backward_overlapping_and_ties() -> None:
    rng = tx.create_generator(21)
    x = tx.randn(2, 2, 5, 5, dtype=tx.FLOAT64, generator=rng)

    # MaxPool2d overlapping + padding
    assert tx.gradcheck(
        lambda t: nn.MaxPool2d(kernel_size=3, stride=2, padding=1)(t).sum(), [x]
    )
    # Deterministic row-major first-index tie-breaking
    tied = tx.tensor([[[[5.0, 5.0], [5.0, 1.0]]]], dtype=tx.FLOAT64, requires_grad=True)
    out = nn.MaxPool2d(2)(tied)
    assert out.item() == 5.0
    out.backward()
    assert tied.grad is not None
    np.testing.assert_array_equal(tied.grad.numpy(), [[[[1.0, 0.0], [0.0, 0.0]]]])

    # AvgPool2d overlapping + padding (count_include_pad=True)
    assert tx.gradcheck(
        lambda t: nn.AvgPool2d(kernel_size=3, stride=2, padding=1)(t).sum(), [x]
    )
    # AdaptiveAvgPool2d overlapping windows (5 -> 3)
    assert tx.gradcheck(lambda t: nn.AdaptiveAvgPool2d((3, 2))(t).sum(), [x])
    # Global average pooling (5 -> 1)
    gap = nn.AdaptiveAvgPool2d(1)(x)
    assert gap.shape == (2, 2, 1, 1)
    np.testing.assert_allclose(
        gap.numpy().squeeze(), x.numpy().mean(axis=(2, 3)), rtol=1e-12
    )

    with pytest.raises(ConfigurationError):
        nn.max_pool2d(x, kernel_size=2, padding=2)
    with pytest.raises(ConfigurationError):
        nn.avg_pool2d(x, kernel_size=2, padding=2)


@pytest.mark.unit
def test_vision_helpers_and_inspection_safety() -> None:
    nhwc = np.arange(2 * 4 * 4 * 3, dtype=np.float32).reshape(2, 4, 4, 3)
    nchw = nn.to_nchw(nhwc, layout="NHWC")
    assert nchw.shape == (2, 3, 4, 4)

    normed = nn.normalize_images(nchw, mean=[0.5, 0.5, 0.5], std=[2.0, 2.0, 2.0])
    assert normed.shape == (2, 3, 4, 4)

    gray = nn.to_nchw(np.zeros((4, 4), dtype=np.float32))
    assert gray.shape == (1, 1, 4, 4)

    model = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, padding=1, generator=tx.create_generator(1)),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )
    conv_layer = model[0]
    assert isinstance(conv_layer, nn.Conv2d)
    k_info = nn.inspect_kernels(conv_layer)
    assert k_info["shape"] == (4, 3, 3, 3)
    # Mutating inspected kernel copy cannot affect model parameter.
    k_info["data"][:] = 999.0
    assert float(np.max(np.abs(conv_layer.weight.numpy()))) < 10.0

    fmaps = nn.capture_feature_maps(model, nchw, max_samples=1)
    assert len(fmaps) == 3
    assert fmaps[0]["shape"] == (1, 4, 4, 4)
    assert fmaps[2]["shape"] == (1, 4, 2, 2)
