"""Dataset abstractions and reproducible splitting for TENSORIX."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np

from tensorix.core.tensor import Tensor
from tensorix.exceptions import ConfigurationError, ShapeError
from tensorix.utils.random import get_generator

__all__ = ["Dataset", "Subset", "TensorDataset", "random_split"]


class Dataset(ABC):
    """Abstract base class for map-style datasets."""

    @abstractmethod
    def __len__(self) -> int:
        """Return total number of samples in the dataset."""

    @abstractmethod
    def __getitem__(self, index: int) -> Any:
        """Return the sample at ``index``."""


class TensorDataset(Dataset):
    """Dataset wrapping aligned ``Tensor`` objects along dimension 0."""

    tensors: tuple[Tensor, ...]

    def __init__(self, *tensors: Tensor) -> None:
        if not tensors:
            raise ConfigurationError("TensorDataset requires at least one Tensor.")
        first_len: int | None = None
        for t in tensors:
            if not isinstance(t, Tensor):
                raise ConfigurationError(
                    f"TensorDataset expects Tensor items, got {type(t).__name__}."
                )
            if t.ndim < 1:
                raise ShapeError(
                    "TensorDataset tensors must have at least 1 dimension."
                )
            if first_len is None:
                first_len = t.shape[0]
            elif t.shape[0] != first_len:
                raise ShapeError(
                    f"TensorDataset length mismatch: expected {first_len}, "
                    f"got {t.shape[0]}."
                )
        self.tensors = tensors

    def __len__(self) -> int:
        return int(self.tensors[0].shape[0])

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        return tuple(t[index] for t in self.tensors)


class Subset(Dataset):
    """View of a ``Dataset`` restricted to the specified indices."""

    dataset: Dataset
    indices: tuple[int, ...]

    def __init__(self, dataset: Dataset, indices: Sequence[int]) -> None:
        ds_len = len(dataset)
        validated: list[int] = []
        for idx in indices:
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise ConfigurationError(f"Subset index must be an int, got {idx!r}.")
            norm = idx + ds_len if idx < 0 else idx
            if norm < 0 or norm >= ds_len:
                raise IndexError(
                    f"Subset index {idx} out of range for dataset of length {ds_len}."
                )
            validated.append(norm)
        self.dataset = dataset
        self.indices = tuple(validated)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Any:
        return self.dataset[self.indices[index]]


def random_split(
    dataset: Dataset,
    lengths: Sequence[int],
    *,
    generator: np.random.Generator | None = None,
) -> list[Subset]:
    """Randomly split a dataset into non-overlapping subsets of given lengths."""
    total = len(dataset)
    if not lengths:
        raise ConfigurationError("random_split lengths must be non-empty.")
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in lengths):
        raise ConfigurationError("random_split lengths must be non-negative integers.")
    if sum(lengths) != total:
        raise ConfigurationError(
            f"Sum of split lengths ({sum(lengths)}) does not equal "
            f"dataset length ({total})."
        )
    rng = get_generator() if generator is None else generator
    perm = [int(i) for i in rng.permutation(total)]
    subsets: list[Subset] = []
    offset = 0
    for length in lengths:
        subsets.append(Subset(dataset, perm[offset : offset + length]))
        offset += length
    return subsets
