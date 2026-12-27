"""Deterministic random number generation utilities built on NumPy."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

from tensorix.exceptions import ConfigurationError

__all__ = [
    "create_generator",
    "get_generator",
    "get_seed",
    "seed_context",
    "set_seed",
]

_global_seed: int | None = None
_global_generator: np.random.Generator = np.random.default_rng()


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigurationError(
            f"Random seed must be a non-negative integer, got {type(seed).__name__}."
        )
    if seed < 0:
        raise ConfigurationError(
            f"Random seed must be a non-negative integer, got {seed}."
        )
    return seed


def create_generator(seed: int | None = None) -> np.random.Generator:
    """Create an isolated ``numpy.random.Generator`` using PCG64."""
    if seed is None:
        return np.random.default_rng()
    validated = _validate_seed(seed)
    return np.random.default_rng(validated)


def set_seed(seed: int) -> np.random.Generator:
    """Seed the framework-wide NumPy generator and return it."""
    global _global_seed, _global_generator
    validated = _validate_seed(seed)
    _global_seed = validated
    _global_generator = np.random.default_rng(validated)
    return _global_generator


def get_seed() -> int | None:
    """Return the last seed passed to ``set_seed``, or ``None`` if unseeded."""
    return _global_seed


def get_generator() -> np.random.Generator:
    """Return the active framework-wide ``numpy.random.Generator``."""
    return _global_generator


@contextmanager
def seed_context(seed: int) -> Iterator[np.random.Generator]:
    """Temporarily replace the global generator with a freshly seeded one.

    Restores the exact previous generator bit-state and recorded seed on exit.
    """
    global _global_seed, _global_generator
    validated = _validate_seed(seed)
    previous_seed = _global_seed
    previous_state = _global_generator.bit_generator.state
    previous_generator = _global_generator
    try:
        _global_seed = validated
        _global_generator = np.random.default_rng(validated)
        yield _global_generator
    finally:
        _global_seed = previous_seed
        previous_generator.bit_generator.state = previous_state
        _global_generator = previous_generator
