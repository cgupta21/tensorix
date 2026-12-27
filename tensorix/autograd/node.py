"""Computational graph node and gradient unbroadcasting utilities."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from tensorix.core.tensor import Tensor

__all__ = ["BackwardFn", "Node", "unbroadcast"]

type BackwardFn = Callable[
    [np.ndarray[Any, Any], tuple[Any, ...]],
    tuple[np.ndarray[Any, Any] | None, ...],
]


class Node:
    """A node in TENSORIX's dynamic reverse-mode computational graph.

    All NumPy arrays stored in ``saved`` should be defensive copies so external
    mutations or buffer tricks cannot corrupt backward differentiation.
    """

    __slots__ = ("_released", "backward_fn", "inputs", "op_name", "output_id", "saved")

    op_name: str
    inputs: tuple[Tensor, ...]
    saved: tuple[Any, ...]
    backward_fn: BackwardFn
    output_id: int
    _released: bool

    def __init__(
        self,
        op_name: str,
        inputs: tuple[Tensor, ...],
        saved: tuple[Any, ...],
        backward_fn: BackwardFn,
    ) -> None:
        self.op_name = op_name
        self.inputs = inputs
        # Defensively copy saved ndarrays so backward state is mutation-safe.
        self.saved = tuple(
            item.copy() if isinstance(item, np.ndarray) else item for item in saved
        )
        self.backward_fn = backward_fn
        self.output_id = 0
        self._released = False

    @property
    def released(self) -> bool:
        """Return ``True`` if this node's graph state has been released."""
        return self._released

    def release(self) -> None:
        """Release references to input tensors and saved arrays."""
        self.inputs = ()
        self.saved = ()
        self._released = True

    def __repr__(self) -> str:
        status = "released" if self._released else f"inputs={len(self.inputs)}"
        return f"Node(op={self.op_name!r}, {status})"


def unbroadcast(
    grad: np.ndarray[Any, Any],
    target_shape: tuple[int, ...],
) -> np.ndarray[Any, Any]:
    """Sum ``grad`` over broadcasted leading and singleton dimensions."""
    if grad.shape == target_shape:
        return grad

    result = grad
    # 1. Sum over extra leading axes introduced by broadcasting.
    ndim_diff = result.ndim - len(target_shape)
    if ndim_diff > 0:
        result = np.sum(result, axis=tuple(range(ndim_diff)))

    # 2. Sum over axes where target_shape had size 1 (keepdims=True).
    singleton_axes = tuple(
        i
        for i, (t_dim, g_dim) in enumerate(zip(target_shape, result.shape, strict=True))
        if t_dim == 1 and g_dim != 1
    )
    if singleton_axes:
        result = np.sum(result, axis=singleton_axes, keepdims=True)

    return np.reshape(result, target_shape)
