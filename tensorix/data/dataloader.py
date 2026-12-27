"""Deterministic DataLoader and default batch collation for TENSORIX."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from tensorix.core import ops
from tensorix.core.tensor import Tensor
from tensorix.data.dataset import Dataset
from tensorix.exceptions import ConfigurationError

__all__ = ["DataLoader", "default_collate"]


def default_collate(batch: list[Any]) -> Any:
    """Collate a list of samples (``Tensor`` or tuples of ``Tensor``) into a batch."""
    if not batch:
        raise ConfigurationError("Cannot collate an empty batch.")
    first = batch[0]
    if isinstance(first, Tensor):
        return ops.stack(batch, axis=0)
    if isinstance(first, tuple):
        return tuple(
            ops.stack([sample[i] for sample in batch], axis=0)
            for i in range(len(first))
        )
    raise ConfigurationError(
        f"default_collate does not support sample type {type(first).__name__}."
    )


class DataLoader:
    """Iterable mini-batch loader with deterministic epoch-specific shuffling."""

    dataset: Dataset
    batch_size: int
    shuffle: bool
    drop_last: bool
    collate_fn: Callable[[list[Any]], Any]
    seed: int | None
    epoch: int

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        *,
        shuffle: bool = False,
        drop_last: bool = False,
        collate_fn: Callable[[list[Any]], Any] | None = None,
        seed: int | None = None,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ConfigurationError(
                f"batch_size must be a positive integer, got {batch_size!r}."
            )
        if batch_size <= 0:
            raise ConfigurationError(
                f"batch_size must be a positive integer, got {batch_size}."
            )
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.collate_fn = default_collate if collate_fn is None else collate_fn
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch index used to derive deterministic shuffle order."""
        if epoch < 0:
            raise ConfigurationError(f"epoch must be >= 0, got {epoch}.")
        self.epoch = int(epoch)

    def _indices(self) -> list[int]:
        n = len(self.dataset)
        if not self.shuffle:
            return list(range(n))
        if self.seed is not None:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        else:
            rng = np.random.default_rng()
        return [int(i) for i in rng.permutation(n)]

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Any]:
        indices = self._indices()
        if self.shuffle:
            self.epoch += 1
        n = len(indices)
        for start in range(0, n, self.batch_size):
            end = start + self.batch_size
            if end > n and self.drop_last:
                break
            batch = [self.dataset[i] for i in indices[start:end]]
            yield self.collate_fn(batch)

    def state_dict(self) -> dict[str, int | None]:
        """Return loader state for deterministic epoch-boundary resume."""
        return {"seed": self.seed, "epoch": self.epoch}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore loader state from a checkpoint dictionary."""
        if "epoch" not in state:
            raise ConfigurationError("DataLoader state must contain 'epoch'.")
        epoch = int(state["epoch"])
        if epoch < 0:
            raise ConfigurationError(f"DataLoader epoch must be >= 0, got {epoch}.")
        self.epoch = epoch
        if "seed" in state and state["seed"] is not None:
            self.seed = int(state["seed"])
