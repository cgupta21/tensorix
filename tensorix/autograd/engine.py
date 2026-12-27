"""Iterative reverse-mode automatic differentiation engine for TENSORIX."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from tensorix.autograd.mode import no_grad
from tensorix.autograd.node import Node
from tensorix.exceptions import AutogradError, DTypeError, ShapeError

if TYPE_CHECKING:
    from tensorix.core.tensor import Tensor

__all__ = ["run_backward"]


def _build_topo_order(root: Tensor) -> list[Node]:
    """Return reachable graph nodes in post-order using iterative DFS.

    Iterative traversal avoids Python recursion-depth errors on deep graphs.
    """
    if root._grad_fn is None:
        return []

    visited: set[int] = set()
    order: list[Node] = []
    stack: list[tuple[Node, bool]] = [(root._grad_fn, False)]

    while stack:
        node, expanded = stack.pop()
        node_id = id(node)
        if expanded:
            order.append(node)
            continue
        if node_id in visited:
            continue
        if node.released:
            raise AutogradError(
                f"Cannot backpropagate through released graph node {node.op_name!r}. "
                "Pass retain_graph=True on the previous backward() call."
            )
        visited.add(node_id)
        stack.append((node, True))
        for inp in node.inputs:
            if inp._grad_fn is not None and id(inp._grad_fn) not in visited:
                stack.append((inp._grad_fn, False))

    return order


def _validate_seed_gradient(
    root: Tensor,
    gradient: Tensor | None,
) -> np.ndarray[Any, Any]:
    if gradient is None:
        if root.size != 1:
            raise AutogradError(
                f"grad can be implicitly created only for scalar outputs, "
                f"got shape {root.shape}."
            )
        return np.ones(root.shape, dtype=root.dtype)

    if not np.issubdtype(gradient.dtype, np.floating):
        raise DTypeError(
            f"Upstream gradient must have a floating-point dtype, "
            f"got {gradient.dtype.name!r}."
        )
    if gradient.shape != root.shape:
        raise ShapeError(
            f"Upstream gradient shape {gradient.shape} does not match "
            f"tensor shape {root.shape}."
        )
    # Defensive copy so external mutation cannot corrupt traversal.
    return gradient._data.astype(root.dtype, copy=True)


def run_backward(
    root: Tensor,
    gradient: Tensor | None = None,
    *,
    retain_graph: bool = False,
) -> None:
    """Execute reverse-mode autodiff starting from ``root``.

    Per-backward intermediate gradients live in a local dictionary separate
    from persistent ``leaf.grad`` buffers. Only leaf tensors with
    ``requires_grad=True`` accumulate gradients into ``.grad``.
    """
    from tensorix.core.tensor import Tensor as TensorCls

    if not root.requires_grad:
        raise AutogradError(
            "Cannot call backward() on a tensor that does not require gradients."
        )

    seed_grad = _validate_seed_gradient(root, gradient)

    if root._grad_fn is None:
        # Leaf tensor backward: accumulate directly into persistent .grad.
        if root._grad is None:
            root._grad = TensorCls._from_validated_ndarray(seed_grad)
        else:
            root._grad = TensorCls._from_validated_ndarray(root._grad._data + seed_grad)
        return

    topo_nodes = _build_topo_order(root)

    # Local per-backward gradient accumulator keyed by tensor object id.
    pending: dict[int, np.ndarray[Any, Any]] = {id(root): seed_grad}
    leaves: dict[int, Tensor] = {}

    with no_grad():
        for node in reversed(topo_nodes):
            grad_out = pending.pop(node.output_id, None)
            if grad_out is None:
                if not retain_graph:
                    node.release()
                continue

            input_grads = node.backward_fn(grad_out, node.saved)
            if len(input_grads) != len(node.inputs):
                raise AutogradError(
                    f"Backward function for {node.op_name!r} returned "
                    f"{len(input_grads)} gradients for {len(node.inputs)} inputs."
                )

            for inp, g_in in zip(node.inputs, input_grads, strict=True):
                if g_in is None or not inp.requires_grad:
                    continue
                g_cast = np.asarray(g_in, dtype=inp.dtype)
                if g_cast.shape != inp.shape:
                    raise ShapeError(
                        f"Backward for {node.op_name!r} produced gradient shape "
                        f"{g_cast.shape}, expected {inp.shape}."
                    )
                inp_id = id(inp)
                if inp_id in pending:
                    pending[inp_id] = pending[inp_id] + g_cast
                else:
                    pending[inp_id] = g_cast.copy()
                if inp.is_leaf:
                    leaves[inp_id] = inp

            if not retain_graph:
                node.release()

        # Accumulate into persistent leaf .grad buffers.
        for leaf_id, leaf in leaves.items():
            g_leaf = pending.get(leaf_id)
            if g_leaf is None:
                continue
            if leaf._grad is None:
                leaf._grad = TensorCls._from_validated_ndarray(g_leaf.copy())
            else:
                leaf._grad = TensorCls._from_validated_ndarray(
                    leaf._grad._data + g_leaf
                )
