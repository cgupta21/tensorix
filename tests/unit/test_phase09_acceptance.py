"""Targeted Phase 09 acceptance checks for Phase 08 security/size limits."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

import tensorix as tx
from tensorix import losses, nn, optim, serialization
from tensorix.exceptions import SerializationError


@pytest.mark.unit
def test_checkpoint_and_model_size_limits_rejected(tmp_path: Path) -> None:
    model = nn.Sequential(nn.Linear(2, 2, generator=tx.create_generator(1)))
    opt = optim.SGD(model.parameters(), lr=0.1)

    m_dir = tmp_path / "model"
    serialization.save_model(model, m_dir)
    with pytest.raises(SerializationError, match="size"):
        serialization.load_model(m_dir, max_bytes=16)

    c_dir = tmp_path / "ckpt"
    serialization.save_checkpoint(c_dir, model=model, optimizer=opt, completed_epoch=1)
    with pytest.raises(SerializationError, match="size"):
        serialization.load_checkpoint(c_dir, model=model, optimizer=opt, max_bytes=16)


@pytest.mark.unit
def test_corrupt_model_json_and_missing_array_rejected(tmp_path: Path) -> None:
    m_dir = tmp_path / "bad_json"
    m_dir.mkdir()
    (m_dir / "model.json").write_text("{not valid json", encoding="utf-8")
    (m_dir / "weights.npz").write_bytes(b"corrupt")
    with pytest.raises(SerializationError, match="JSON"):
        serialization.load_model(m_dir)

    valid_dir = tmp_path / "missing_arr"
    model = nn.Sequential(nn.Linear(2, 2, generator=tx.create_generator(2)))
    serialization.save_model(model, valid_dir)
    meta_path = valid_dir / "model.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["array_manifest"]["99.nonexistent"] = {"shape": [1], "dtype": "float32"}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(SerializationError, match="Missing"):
        serialization.load_model(valid_dir)


@pytest.mark.unit
def test_oversized_conv_window_backward_matches_default() -> None:
    rng = tx.create_generator(11)
    x = tx.randn(2, 2, 6, 6, dtype=tx.FLOAT64, generator=rng, requires_grad=True)
    w = tx.randn(3, 2, 3, 3, dtype=tx.FLOAT64, generator=rng, requires_grad=True)
    b = tx.randn(3, dtype=tx.FLOAT64, generator=rng, requires_grad=True)

    # Budget of 1 byte forces single-sample chunking across both fwd and bwd.
    y1 = nn.conv2d(x, w, b, padding=1, memory_budget_bytes=1).sum()
    y1.backward()
    assert x.grad is not None and w.grad is not None and b.grad is not None
    gx1, gw1, gb1 = x.grad.numpy(), w.grad.numpy(), b.grad.numpy()

    x.zero_grad()
    w.zero_grad()
    b.zero_grad()
    y2 = nn.conv2d(x, w, b, padding=1).sum()
    y2.backward()
    assert x.grad is not None and w.grad is not None and b.grad is not None
    np.testing.assert_allclose(gx1, x.grad.numpy(), rtol=1e-12)
    np.testing.assert_allclose(gw1, w.grad.numpy(), rtol=1e-12)
    np.testing.assert_allclose(gb1, b.grad.numpy(), rtol=1e-12)
    assert losses.MSELoss is not None


@pytest.mark.unit
def test_npz_archive_traversal_and_decompression_limit_rejected(tmp_path: Path) -> None:
    model = nn.Sequential(nn.Linear(2, 2, generator=tx.create_generator(3)))
    m_dir = tmp_path / "bomb"
    serialization.save_model(model, m_dir)
    arr_path = m_dir / "weights.npz"

    # Overwrite with a small compressed zip whose uncompressed payload exceeds cap.
    with zipfile.ZipFile(arr_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("0.weight.npy", b"0" * 64_000)
    with pytest.raises(SerializationError, match="Decompressed archive"):
        serialization.load_model(m_dir, max_bytes=4_096)

    # Overwrite with a zip containing a path traversal member.
    with zipfile.ZipFile(arr_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("../escape.npy", b"0")
    with pytest.raises(SerializationError, match="Unsafe archive member"):
        serialization.load_model(m_dir)
