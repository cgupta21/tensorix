"""Context-local gradient tracking mode management for TENSORIX."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

__all__ = [
    "enable_grad",
    "is_grad_enabled",
    "no_grad",
    "set_grad_enabled",
]

_grad_enabled: ContextVar[bool] = ContextVar("tensorix_grad_enabled", default=True)


def is_grad_enabled() -> bool:
    """Return ``True`` if autograd graph construction is active in this context."""
    return _grad_enabled.get()


@contextmanager
def set_grad_enabled(mode: bool) -> Iterator[None]:
    """Temporarily set gradient tracking to ``mode`` in the current context."""
    token = _grad_enabled.set(bool(mode))
    try:
        yield
    finally:
        _grad_enabled.reset(token)


@contextmanager
def no_grad() -> Iterator[None]:
    """Disable autograd graph construction inside the ``with`` block."""
    with set_grad_enabled(False):
        yield


@contextmanager
def enable_grad() -> Iterator[None]:
    """Enable autograd graph construction inside the ``with`` block."""
    with set_grad_enabled(True):
        yield
