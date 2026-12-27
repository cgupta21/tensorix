"""Local-file MNIST IDX loader (no automatic downloads).

Trusted mirror reference (manual download only):
  https://storage.googleapis.com/cvdf-datasets/mnist/
    - train-images-idx3-ubyte.gz
    - train-labels-idx1-ubyte.gz
    - t10k-images-idx3-ubyte.gz
    - t10k-labels-idx1-ubyte.gz
"""

from __future__ import annotations

import gzip
import hashlib
import struct
from pathlib import Path
from typing import Any

import numpy as np

from tensorix.core.tensor import Tensor
from tensorix.data.dataset import Dataset
from tensorix.dtypes import FLOAT32, INT64
from tensorix.exceptions import SerializationError

__all__ = [
    "MNISTLocalDataset",
    "read_idx_images",
    "read_idx_labels",
    "verify_file_sha256",
]

_IDX_IMAGES_MAGIC = 2051
_IDX_LABELS_MAGIC = 2049


def _open_maybe_gzip(path: Path) -> Any:
    with path.open("rb") as fh:
        head = fh.read(2)
    if head == b"\x1f\x8b":
        return gzip.open(path, "rb")
    return path.open("rb")


def verify_file_sha256(path: str | Path, expected_sha256: str) -> bool:
    """Verify SHA-256 checksum of a locally downloaded dataset file."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().lower() == expected_sha256.strip().lower()


def read_idx_images(path: str | Path) -> np.ndarray[Any, Any]:
    """Read an uncompressed or gzip-compressed IDX3 image file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise SerializationError(f"MNIST images file not found: {file_path}")
    with _open_maybe_gzip(file_path) as fh:
        header = fh.read(16)
        if len(header) != 16:
            raise SerializationError(f"Truncated IDX3 header in {file_path}.")
        magic, count, rows, cols = struct.unpack(">IIII", header)
        if magic != _IDX_IMAGES_MAGIC:
            raise SerializationError(
                f"Invalid IDX3 magic number {magic} (expected {_IDX_IMAGES_MAGIC})."
            )
        expected = count * rows * cols
        raw = fh.read()
        if len(raw) != expected:
            raise SerializationError(
                f"IDX3 payload size mismatch: expected {expected} bytes, "
                f"got {len(raw)}."
            )
    return np.frombuffer(raw, dtype=np.uint8).reshape(count, rows, cols).copy()


def read_idx_labels(path: str | Path) -> np.ndarray[Any, Any]:
    """Read an uncompressed or gzip-compressed IDX1 label file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise SerializationError(f"MNIST labels file not found: {file_path}")
    with _open_maybe_gzip(file_path) as fh:
        header = fh.read(8)
        if len(header) != 8:
            raise SerializationError(f"Truncated IDX1 header in {file_path}.")
        magic, count = struct.unpack(">II", header)
        if magic != _IDX_LABELS_MAGIC:
            raise SerializationError(
                f"Invalid IDX1 magic number {magic} (expected {_IDX_LABELS_MAGIC})."
            )
        raw = fh.read()
        if len(raw) != count:
            raise SerializationError(
                f"IDX1 payload size mismatch: expected {count} bytes, got {len(raw)}."
            )
    return np.frombuffer(raw, dtype=np.uint8).copy()


class MNISTLocalDataset(Dataset):
    """Map-style dataset backed by locally provided MNIST IDX files."""

    images: Tensor
    labels: Tensor

    def __init__(
        self,
        images_path: str | Path,
        labels_path: str | Path,
        *,
        normalize: bool = True,
        flatten: bool = False,
    ) -> None:
        raw_images = read_idx_images(images_path)
        raw_labels = read_idx_labels(labels_path)
        if raw_images.shape[0] != raw_labels.shape[0]:
            raise SerializationError(
                f"MNIST image/label count mismatch: "
                f"{raw_images.shape[0]} vs {raw_labels.shape[0]}."
            )
        img_arr = raw_images.astype(np.float32)
        if normalize:
            img_arr = img_arr / 255.0
        if flatten:
            img_arr = img_arr.reshape(img_arr.shape[0], -1)
        self.images = Tensor._from_validated_ndarray(img_arr)
        self.labels = Tensor._from_validated_ndarray(raw_labels.astype(INT64))
        _ = FLOAT32

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return (self.images[index], self.labels[index])
