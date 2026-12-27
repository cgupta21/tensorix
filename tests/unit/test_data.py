"""Unit tests for Dataset, DataLoader, transforms, and local MNIST IDX loader."""

from __future__ import annotations

import gzip
import hashlib
import struct
from pathlib import Path

import numpy as np
import pytest

import tensorix as tx
from tensorix import data
from tensorix.exceptions import ConfigurationError, DTypeError, SerializationError


@pytest.mark.unit
def test_tensor_dataset_subset_and_random_split() -> None:
    x = tx.arange(10).reshape(10, 1).astype(tx.FLOAT32)
    y = tx.arange(10)
    ds = data.TensorDataset(x, y)
    assert len(ds) == 10

    sub = data.Subset(ds, [0, 3, -1])
    assert len(sub) == 3
    assert sub[2][1].item() == 9

    s1_a, s1_b = data.random_split(ds, [7, 3], generator=tx.create_generator(5))
    s2_a, s2_b = data.random_split(ds, [7, 3], generator=tx.create_generator(5))
    assert s1_a.indices == s2_a.indices
    assert s1_b.indices == s2_b.indices
    assert len(set(s1_a.indices) & set(s1_b.indices)) == 0

    with pytest.raises(ConfigurationError):
        data.random_split(ds, [6, 3])
    with pytest.raises(IndexError):
        data.Subset(ds, [99])


@pytest.mark.unit
def test_dataloader_deterministic_epoch_shuffle_and_drop_last() -> None:
    x = tx.arange(10).reshape(10, 1).astype(tx.FLOAT32)
    y = tx.arange(10)
    ds = data.TensorDataset(x, y)

    l1 = data.DataLoader(ds, batch_size=4, shuffle=True, seed=123)
    l2 = data.DataLoader(ds, batch_size=4, shuffle=True, seed=123)
    assert len(l1) == 3

    ep0_a = [b[1].tolist() for b in l1]
    ep0_b = [b[1].tolist() for b in l2]
    assert ep0_a == ep0_b
    assert len(ep0_a[-1]) == 2  # incomplete final batch

    # Epoch 1 shuffles differently from epoch 0.
    ep1_a = [b[1].tolist() for b in l1]
    assert ep1_a != ep0_a

    # drop_last discards incomplete final batch
    dropped = data.DataLoader(ds, batch_size=4, drop_last=True)
    assert len(dropped) == 2
    assert all(b[0].shape[0] == 4 for b in dropped)

    # State restore reproduces exact next epoch
    saved = l1.state_dict()
    l3 = data.DataLoader(ds, batch_size=4, shuffle=True, seed=0)
    l3.load_state_dict(saved)
    assert [b[1].tolist() for b in l1] == [b[1].tolist() for b in l3]

    with pytest.raises(ConfigurationError):
        data.DataLoader(ds, batch_size=0)


@pytest.mark.unit
def test_transforms_and_one_hot() -> None:
    x_train = tx.tensor([[0.0, 10.0], [2.0, 20.0], [4.0, 30.0]], dtype=tx.FLOAT64)
    x_val = tx.tensor([[6.0, 40.0]], dtype=tx.FLOAT64)

    norm = data.Normalizer()
    with pytest.raises(ConfigurationError):
        norm.transform(x_val)
    t_train = norm.fit_transform(x_train)
    np.testing.assert_allclose(t_train.numpy(), [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
    # Fitted strictly on train data: val extrapolates to 1.5, not refit to 1.0!
    np.testing.assert_allclose(norm.transform(x_val).numpy(), [[1.5, 1.5]])

    scaler = data.StandardScaler()
    s_train = scaler.fit_transform(x_train)
    np.testing.assert_allclose(s_train.numpy().mean(axis=0), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(s_train.numpy().std(axis=0), [1.0, 1.0], rtol=1e-12)

    oh = data.one_hot(tx.tensor([0, 2, 1], dtype=tx.INT64), num_classes=3)
    np.testing.assert_array_equal(
        oh.numpy(),
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
    )
    with pytest.raises(DTypeError):
        data.one_hot(tx.tensor([0.0]), num_classes=2)


@pytest.mark.unit
def test_mnist_local_idx_loader_plain_and_gzip(tmp_path: Path) -> None:
    count, rows, cols = 4, 2, 2
    imgs = np.arange(count * rows * cols, dtype=np.uint8).reshape(count, rows, cols)
    lbls = np.array([1, 3, 0, 2], dtype=np.uint8)

    img_bytes = struct.pack(">IIII", 2051, count, rows, cols) + imgs.tobytes()
    lbl_bytes = struct.pack(">II", 2049, count) + lbls.tobytes()

    img_path = tmp_path / "images-idx3-ubyte"
    lbl_path = tmp_path / "labels-idx1-ubyte.gz"
    img_path.write_bytes(img_bytes)
    with gzip.open(lbl_path, "wb") as fh:
        fh.write(lbl_bytes)

    expected_hash = hashlib.sha256(img_bytes).hexdigest()
    assert data.verify_file_sha256(img_path, expected_hash) is True
    assert data.verify_file_sha256(img_path, "0" * 64) is False

    ds = data.MNISTLocalDataset(img_path, lbl_path, normalize=True, flatten=True)
    assert len(ds) == 4
    sample_x, sample_y = ds[1]
    assert sample_x.shape == (4,)
    assert sample_y.item() == 3

    bad_path = tmp_path / "bad.idx"
    bad_path.write_bytes(struct.pack(">IIII", 9999, 1, 2, 2) + b"\x00\x00\x00\x00")
    with pytest.raises(SerializationError, match="magic"):
        data.read_idx_images(bad_path)
