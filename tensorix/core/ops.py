"""Vectorized NumPy-backed tensor operations with autograd graph attachment."""

from __future__ import annotations

import builtins
from collections.abc import Sequence
from typing import Any

import numpy as np

from tensorix.autograd import functions as bwd
from tensorix.autograd.mode import is_grad_enabled
from tensorix.autograd.node import BackwardFn, Node
from tensorix.config import get_config
from tensorix.core.tensor import Tensor, TensorInput
from tensorix.dtypes import FLOAT64, INT64, promote_dtypes
from tensorix.exceptions import ShapeError

__all__ = [
    "abs",
    "add",
    "argmax",
    "argmin",
    "concatenate",
    "cos",
    "dot",
    "eq",
    "exp",
    "flatten",
    "floor_div",
    "ge",
    "gt",
    "le",
    "log",
    "lt",
    "matmul",
    "max",
    "mean",
    "min",
    "mod",
    "mul",
    "ne",
    "neg",
    "permute",
    "pos",
    "pow",
    "reshape",
    "sin",
    "split",
    "sqrt",
    "squeeze",
    "stack",
    "std",
    "sub",
    "sum",
    "tanh",
    "transpose",
    "true_div",
    "unsqueeze",
    "var",
]


def _as_tensor(value: TensorInput) -> Tensor:
    return value if isinstance(value, Tensor) else Tensor(value)


def _float_promotion(dtype: np.dtype[np.generic]) -> np.dtype[np.generic]:
    """Promote integer/boolean dtypes to floating-point for continuous math ops."""
    if np.issubdtype(dtype, np.floating):
        return dtype
    if dtype == INT64:
        return FLOAT64
    return get_config().default_float_dtype


def _prepare_binary(
    a: TensorInput,
    b: TensorInput,
    *,
    force_float: bool = False,
) -> tuple[
    Tensor,
    Tensor,
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.dtype[np.generic],
]:
    ta = _as_tensor(a)
    tb = _as_tensor(b)
    target = promote_dtypes(ta.dtype, tb.dtype)
    if force_float:
        target = _float_promotion(target)
    return (
        ta,
        tb,
        ta._data.astype(target, copy=False),
        tb._data.astype(target, copy=False),
        target,
    )


def _attach(
    data: np.ndarray[Any, Any],
    op_name: str,
    inputs: tuple[Tensor, ...],
    saved: tuple[Any, ...],
    backward_fn: BackwardFn,
) -> Tensor:
    """Wrap ``data`` in a Tensor, attaching a graph Node when tracking grads."""
    if (
        is_grad_enabled()
        and any(inp.requires_grad for inp in inputs)
        and np.issubdtype(data.dtype, np.floating)
    ):
        node = Node(op_name, inputs, saved, backward_fn)
        out = Tensor._from_validated_ndarray(data, requires_grad=True, grad_fn=node)
        node.output_id = id(out)
        return out
    return Tensor._from_validated_ndarray(data)


def _broadcast_call(
    fn: Any,
    a: TensorInput,
    b: TensorInput,
    *,
    force_float: bool = False,
    op_name: str | None = None,
    backward_fn: BackwardFn | None = None,
    save_inputs: bool = False,
) -> Tensor:
    ta, tb, xa, xb, target = _prepare_binary(a, b, force_float=force_float)
    try:
        result = fn(xa, xb)
    except ValueError as exc:
        raise ShapeError(
            f"Incompatible shapes {xa.shape} and {xb.shape}: {exc}"
        ) from exc
    out_arr = np.asarray(result, dtype=target)
    if op_name is not None and backward_fn is not None:
        if save_inputs:
            saved: tuple[Any, ...] = (
                xa,
                xb,
                ta.shape,
                tb.shape,
                ta.requires_grad,
                tb.requires_grad,
            )
        else:
            saved = (ta.shape, tb.shape, ta.requires_grad, tb.requires_grad)
        return _attach(out_arr, op_name, (ta, tb), saved, backward_fn)
    return Tensor._from_validated_ndarray(out_arr)


def _compare_call(fn: Any, a: TensorInput, b: TensorInput) -> Tensor:
    _, _, xa, xb, _ = _prepare_binary(a, b, force_float=False)
    try:
        result = fn(xa, xb)
    except ValueError as exc:
        raise ShapeError(
            f"Incompatible shapes {xa.shape} and {xb.shape}: {exc}"
        ) from exc
    return Tensor._from_validated_ndarray(np.asarray(result, dtype=np.bool_))


def _normalize_axis(axis: int, ndim: int) -> int:
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise ShapeError(f"Axis must be an integer, got {axis!r}.")
    normalized = axis + ndim if axis < 0 else axis
    if normalized < 0 or normalized >= ndim:
        raise ShapeError(
            f"Axis {axis} is out of bounds for tensor with {ndim} dimensions."
        )
    return normalized


def _normalize_axes(
    axis: int | tuple[int, ...] | None,
    ndim: int,
) -> int | tuple[int, ...] | None:
    if axis is None:
        return None
    if isinstance(axis, int):
        return _normalize_axis(axis, ndim)
    seen: set[int] = set()
    normalized: list[int] = []
    for ax in axis:
        n = _normalize_axis(ax, ndim)
        if n in seen:
            raise ShapeError(f"Duplicate axis {ax} in reduction axes {axis}.")
        seen.add(n)
        normalized.append(n)
    return tuple(normalized)


def _reduction_size(shape: tuple[int, ...], axis: int | tuple[int, ...] | None) -> int:
    if axis is None:
        total = 1
        for dim in shape:
            total *= dim
        return total
    axes = (axis,) if isinstance(axis, int) else axis
    total = 1
    for ax in axes:
        total *= shape[ax]
    return total


# ----------------------------------------------------------------------
# Arithmetic Operators
# ----------------------------------------------------------------------
def add(a: TensorInput, b: TensorInput) -> Tensor:
    """Elementwise addition with broadcasting."""
    return _broadcast_call(
        np.add, a, b, op_name="add", backward_fn=bwd.add_backward, save_inputs=False
    )


def sub(a: TensorInput, b: TensorInput) -> Tensor:
    """Elementwise subtraction with broadcasting."""
    return _broadcast_call(
        np.subtract,
        a,
        b,
        op_name="sub",
        backward_fn=bwd.sub_backward,
        save_inputs=False,
    )


def mul(a: TensorInput, b: TensorInput) -> Tensor:
    """Elementwise multiplication with broadcasting."""
    return _broadcast_call(
        np.multiply, a, b, op_name="mul", backward_fn=bwd.mul_backward, save_inputs=True
    )


def true_div(a: TensorInput, b: TensorInput) -> Tensor:
    """Elementwise true division with float promotion for integers/bools."""
    return _broadcast_call(
        np.true_divide,
        a,
        b,
        force_float=True,
        op_name="true_div",
        backward_fn=bwd.true_div_backward,
        save_inputs=True,
    )


def floor_div(a: TensorInput, b: TensorInput) -> Tensor:
    """Elementwise floor division (nondifferentiable; output detached)."""
    return _broadcast_call(np.floor_divide, a, b)


def mod(a: TensorInput, b: TensorInput) -> Tensor:
    """Elementwise remainder (nondifferentiable; output detached)."""
    return _broadcast_call(np.remainder, a, b)


def pow(a: TensorInput, b: TensorInput) -> Tensor:
    """Elementwise exponentiation with broadcasting."""
    ta, tb, xa, xb, target = _prepare_binary(a, b)
    try:
        result = np.power(xa, xb)
    except ValueError as exc:
        raise ShapeError(
            f"Incompatible shapes {xa.shape} and {xb.shape}: {exc}"
        ) from exc
    out_arr = np.asarray(result, dtype=target)
    saved = (xa, xb, out_arr, ta.shape, tb.shape, ta.requires_grad, tb.requires_grad)
    return _attach(out_arr, "pow", (ta, tb), saved, bwd.pow_backward)


def neg(a: TensorInput) -> Tensor:
    """Elementwise unary negation."""
    ta = _as_tensor(a)
    out_arr = np.asarray(np.negative(ta._data), dtype=ta.dtype)
    return _attach(out_arr, "neg", (ta,), (), bwd.neg_backward)


def pos(a: TensorInput) -> Tensor:
    """Elementwise unary plus (returns an independent copy)."""
    ta = _as_tensor(a)
    out_arr = ta._data.copy()
    return _attach(
        out_arr,
        "pos",
        (ta,),
        (ta.dtype,),
        bwd.astype_backward,
    )


def abs(a: TensorInput) -> Tensor:
    """Elementwise absolute value (subgradient 0 at 0)."""
    ta = _as_tensor(a)
    out_arr = np.asarray(np.abs(ta._data), dtype=ta.dtype)
    return _attach(out_arr, "abs", (ta,), (ta._data,), bwd.abs_backward)


def matmul(a: TensorInput, b: TensorInput) -> Tensor:
    """Matrix multiplication supporting 1-D, 2-D, and batched N-D tensors."""
    ta, tb, xa, xb, target = _prepare_binary(a, b)
    if xa.ndim == 0 or xb.ndim == 0:
        raise ShapeError(
            f"matmul does not support 0-D tensors, got {xa.shape} and {xb.shape}."
        )
    try:
        result = np.matmul(xa, xb)
    except ValueError as exc:
        raise ShapeError(
            f"Incompatible shapes for matmul: {xa.shape} and {xb.shape} ({exc})."
        ) from exc
    out_arr = np.asarray(result, dtype=target)
    saved = (xa, xb, ta.requires_grad, tb.requires_grad)
    return _attach(out_arr, "matmul", (ta, tb), saved, bwd.matmul_backward)


def dot(a: TensorInput, b: TensorInput) -> Tensor:
    """Dot product following NumPy semantics across scalars, 1-D, 2-D, and N-D."""
    ta, tb, xa, xb, target = _prepare_binary(a, b)
    try:
        result = np.dot(xa, xb)
    except ValueError as exc:
        raise ShapeError(
            f"Incompatible shapes for dot: {xa.shape} and {xb.shape} ({exc})."
        ) from exc
    out_arr = np.asarray(result, dtype=target)
    saved = (xa, xb, ta.requires_grad, tb.requires_grad)
    return _attach(out_arr, "dot", (ta, tb), saved, bwd.dot_backward)


# ----------------------------------------------------------------------
# Comparisons (nondifferentiable; return detached bool tensors)
# ----------------------------------------------------------------------
def eq(a: TensorInput, b: TensorInput) -> Tensor:
    """Elementwise equality returning a boolean tensor."""
    return _compare_call(np.equal, a, b)


def ne(a: TensorInput, b: TensorInput) -> Tensor:
    """Elementwise inequality returning a boolean tensor."""
    return _compare_call(np.not_equal, a, b)


def lt(a: TensorInput, b: TensorInput) -> Tensor:
    """Elementwise less-than returning a boolean tensor."""
    return _compare_call(np.less, a, b)


def le(a: TensorInput, b: TensorInput) -> Tensor:
    """Elementwise less-than-or-equal returning a boolean tensor."""
    return _compare_call(np.less_equal, a, b)


def gt(a: TensorInput, b: TensorInput) -> Tensor:
    """Elementwise greater-than returning a boolean tensor."""
    return _compare_call(np.greater, a, b)


def ge(a: TensorInput, b: TensorInput) -> Tensor:
    """Elementwise greater-than-or-equal returning a boolean tensor."""
    return _compare_call(np.greater_equal, a, b)


# ----------------------------------------------------------------------
# Elementwise Unary Math
# ----------------------------------------------------------------------
def _unary_float_call(
    fn: Any,
    a: TensorInput,
    *,
    op_name: str,
    backward_fn: BackwardFn,
    save_output: bool = False,
) -> Tensor:
    ta = _as_tensor(a)
    target = _float_promotion(ta.dtype)
    xa = ta._data.astype(target, copy=False)
    out_arr = np.asarray(fn(xa), dtype=target)
    saved: tuple[Any, ...] = (out_arr,) if save_output else (xa,)
    return _attach(out_arr, op_name, (ta,), saved, backward_fn)


def exp(a: TensorInput) -> Tensor:
    """Elementwise exponential."""
    return _unary_float_call(
        np.exp, a, op_name="exp", backward_fn=bwd.exp_backward, save_output=True
    )


def log(a: TensorInput) -> Tensor:
    """Elementwise natural logarithm."""
    return _unary_float_call(np.log, a, op_name="log", backward_fn=bwd.log_backward)


def sqrt(a: TensorInput) -> Tensor:
    """Elementwise square root."""
    return _unary_float_call(
        np.sqrt, a, op_name="sqrt", backward_fn=bwd.sqrt_backward, save_output=True
    )


def sin(a: TensorInput) -> Tensor:
    """Elementwise sine."""
    return _unary_float_call(np.sin, a, op_name="sin", backward_fn=bwd.sin_backward)


def cos(a: TensorInput) -> Tensor:
    """Elementwise cosine."""
    return _unary_float_call(np.cos, a, op_name="cos", backward_fn=bwd.cos_backward)


def tanh(a: TensorInput) -> Tensor:
    """Elementwise hyperbolic tangent."""
    return _unary_float_call(
        np.tanh, a, op_name="tanh", backward_fn=bwd.tanh_backward, save_output=True
    )


# ----------------------------------------------------------------------
# Reductions
# ----------------------------------------------------------------------
def sum(
    a: TensorInput,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
) -> Tensor:
    """Sum tensor elements along the given axis or across all elements."""
    ta = _as_tensor(a)
    norm_axis = _normalize_axes(axis, ta.ndim)
    target = INT64 if ta.dtype == np.bool_ else ta.dtype
    result: Any = np.sum(
        ta._data,
        axis=norm_axis,
        keepdims=keepdims,  # type: ignore[call-overload]
        dtype=target,
    )
    out_arr = np.asarray(result, dtype=target)
    return _attach(
        out_arr, "sum", (ta,), (ta.shape, norm_axis, keepdims), bwd.sum_backward
    )


def mean(
    a: TensorInput,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
) -> Tensor:
    """Arithmetic mean along the given axis or across all elements."""
    ta = _as_tensor(a)
    norm_axis = _normalize_axes(axis, ta.ndim)
    target = _float_promotion(ta.dtype)
    xa = ta._data.astype(target, copy=False)
    result: Any = np.mean(
        xa,
        axis=norm_axis,
        keepdims=keepdims,  # type: ignore[call-overload]
        dtype=target,
    )
    out_arr = np.asarray(result, dtype=target)
    count = _reduction_size(ta.shape, norm_axis)
    return _attach(
        out_arr,
        "mean",
        (ta,),
        (ta.shape, norm_axis, keepdims, count),
        bwd.mean_backward,
    )


def min(
    a: TensorInput,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
) -> Tensor:
    """Minimum element along the given axis (ties split gradient equally)."""
    ta = _as_tensor(a)
    norm_axis = _normalize_axes(axis, ta.ndim)
    if _reduction_size(ta.shape, norm_axis) == 0:
        raise ShapeError(
            f"Cannot compute min() over an empty reduction axis for shape {ta.shape}."
        )
    result: Any = np.min(
        ta._data,
        axis=norm_axis,
        keepdims=keepdims,  # type: ignore[call-overload]
    )
    out_arr = np.asarray(result, dtype=ta.dtype)
    return _attach(
        out_arr,
        "min",
        (ta,),
        (ta._data, out_arr, norm_axis, keepdims),
        bwd.min_backward,
    )


def max(
    a: TensorInput,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
) -> Tensor:
    """Maximum element along the given axis (ties split gradient equally)."""
    ta = _as_tensor(a)
    norm_axis = _normalize_axes(axis, ta.ndim)
    if _reduction_size(ta.shape, norm_axis) == 0:
        raise ShapeError(
            f"Cannot compute max() over an empty reduction axis for shape {ta.shape}."
        )
    result: Any = np.max(
        ta._data,
        axis=norm_axis,
        keepdims=keepdims,  # type: ignore[call-overload]
    )
    out_arr = np.asarray(result, dtype=ta.dtype)
    return _attach(
        out_arr,
        "max",
        (ta,),
        (ta._data, out_arr, norm_axis, keepdims),
        bwd.max_backward,
    )


def var(
    a: TensorInput,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    ddof: int = 0,
) -> Tensor:
    """Variance along the given axis or across all elements."""
    ta = _as_tensor(a)
    norm_axis = _normalize_axes(axis, ta.ndim)
    target = _float_promotion(ta.dtype)
    xa = ta._data.astype(target, copy=False)
    result: Any = np.var(
        xa,
        axis=norm_axis,
        keepdims=keepdims,  # type: ignore[call-overload]
        ddof=ddof,
        dtype=target,
    )
    out_arr = np.asarray(result, dtype=target)
    mean_arr: Any = np.mean(
        xa,
        axis=norm_axis,
        keepdims=True,
        dtype=target,
    )
    count = _reduction_size(ta.shape, norm_axis)
    return _attach(
        out_arr,
        "var",
        (ta,),
        (xa, np.asarray(mean_arr, dtype=target), norm_axis, keepdims, count, ddof),
        bwd.var_backward,
    )


def std(
    a: TensorInput,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
    ddof: int = 0,
) -> Tensor:
    """Standard deviation along the given axis or across all elements."""
    ta = _as_tensor(a)
    norm_axis = _normalize_axes(axis, ta.ndim)
    target = _float_promotion(ta.dtype)
    xa = ta._data.astype(target, copy=False)
    result: Any = np.std(
        xa,
        axis=norm_axis,
        keepdims=keepdims,  # type: ignore[call-overload]
        ddof=ddof,
        dtype=target,
    )
    out_arr = np.asarray(result, dtype=target)
    mean_arr: Any = np.mean(
        xa,
        axis=norm_axis,
        keepdims=True,
        dtype=target,
    )
    count = _reduction_size(ta.shape, norm_axis)
    return _attach(
        out_arr,
        "std",
        (ta,),
        (
            xa,
            np.asarray(mean_arr, dtype=target),
            out_arr,
            norm_axis,
            keepdims,
            count,
            ddof,
        ),
        bwd.std_backward,
    )


def argmin(
    a: TensorInput,
    axis: int | None = None,
    *,
    keepdims: bool = False,
) -> Tensor:
    """Indices of minimum values (nondifferentiable; returns ``int64`` tensor)."""
    ta = _as_tensor(a)
    norm_axis = None if axis is None else _normalize_axis(axis, ta.ndim)
    if _reduction_size(ta.shape, norm_axis) == 0:
        raise ShapeError(
            f"Cannot compute argmin() over empty reduction axis for shape {ta.shape}."
        )
    result: Any = np.argmin(
        ta._data,
        axis=norm_axis,
        keepdims=keepdims,  # type: ignore[call-overload]
    )
    return Tensor._from_validated_ndarray(np.asarray(result, dtype=INT64))


def argmax(
    a: TensorInput,
    axis: int | None = None,
    *,
    keepdims: bool = False,
) -> Tensor:
    """Indices of maximum values (nondifferentiable; returns ``int64`` tensor)."""
    ta = _as_tensor(a)
    norm_axis = None if axis is None else _normalize_axis(axis, ta.ndim)
    if _reduction_size(ta.shape, norm_axis) == 0:
        raise ShapeError(
            f"Cannot compute argmax() over empty reduction axis for shape {ta.shape}."
        )
    result: Any = np.argmax(
        ta._data,
        axis=norm_axis,
        keepdims=keepdims,  # type: ignore[call-overload]
    )
    return Tensor._from_validated_ndarray(np.asarray(result, dtype=INT64))


# ----------------------------------------------------------------------
# Shape Manipulation
# ----------------------------------------------------------------------
def reshape(a: TensorInput, shape: tuple[int, ...]) -> Tensor:
    """Return a tensor with the same elements arranged into ``shape``."""
    ta = _as_tensor(a)
    try:
        reshaped = np.reshape(ta._data, shape)
    except ValueError as exc:
        raise ShapeError(
            f"Cannot reshape tensor of shape {ta.shape} into {shape}: {exc}"
        ) from exc
    return _attach(reshaped.copy(), "reshape", (ta,), (ta.shape,), bwd.reshape_backward)


def flatten(a: TensorInput) -> Tensor:
    """Return a contiguous 1-D copy of the tensor."""
    ta = _as_tensor(a)
    return _attach(
        ta._data.flatten(), "flatten", (ta,), (ta.shape,), bwd.reshape_backward
    )


def squeeze(
    a: TensorInput,
    axis: int | tuple[int, ...] | None = None,
) -> Tensor:
    """Remove singleton dimensions (optionally restricted to ``axis``)."""
    ta = _as_tensor(a)
    norm_axis = _normalize_axes(axis, ta.ndim)
    try:
        squeezed = np.squeeze(ta._data, axis=norm_axis)
    except ValueError as exc:
        raise ShapeError(
            f"Cannot squeeze axis {axis} for shape {ta.shape}: {exc}"
        ) from exc
    return _attach(
        np.asarray(squeezed).copy(), "squeeze", (ta,), (ta.shape,), bwd.reshape_backward
    )


def unsqueeze(a: TensorInput, axis: int) -> Tensor:
    """Insert a singleton dimension at ``axis``."""
    ta = _as_tensor(a)
    norm_axis = _normalize_axis(axis, ta.ndim + 1)
    expanded = np.expand_dims(ta._data, axis=norm_axis)
    return _attach(
        np.asarray(expanded).copy(),
        "unsqueeze",
        (ta,),
        (ta.shape,),
        bwd.reshape_backward,
    )


def transpose(a: TensorInput, axes: tuple[int, ...] | None = None) -> Tensor:
    """Reverse or permute the axes of a tensor."""
    ta = _as_tensor(a)
    if axes is not None:
        if len(axes) != ta.ndim:
            raise ShapeError(
                f"axes length {len(axes)} does not match tensor ndim {ta.ndim}."
            )
        norm_axes = tuple(_normalize_axis(ax, ta.ndim) for ax in axes)
        if len(set(norm_axes)) != ta.ndim:
            raise ShapeError(f"Repeated axis in transpose axes {axes}.")
    else:
        norm_axes = None
    transposed = np.transpose(ta._data, axes=norm_axes)
    return _attach(
        np.asarray(transposed).copy(),
        "transpose",
        (ta,),
        (norm_axes,),
        bwd.transpose_backward,
    )


def permute(a: TensorInput, axes: tuple[int, ...]) -> Tensor:
    """Permute tensor dimensions according to ``axes``."""
    return transpose(a, axes=axes)


# ----------------------------------------------------------------------
# Combining & Splitting
# ----------------------------------------------------------------------
def _promote_sequence_dtype(tensors: Sequence[Tensor]) -> np.dtype[np.generic]:
    dtype = tensors[0].dtype
    for item in tensors[1:]:
        dtype = promote_dtypes(dtype, item.dtype)
    return dtype


def concatenate(tensors: Sequence[TensorInput], axis: int = 0) -> Tensor:
    """Join a sequence of tensors along an existing axis."""
    if not tensors:
        raise ShapeError("concatenate requires at least one tensor.")
    items = [_as_tensor(t) for t in tensors]
    norm_axis = _normalize_axis(axis, items[0].ndim)
    target = _promote_sequence_dtype(items)
    arrays = [t._data.astype(target, copy=False) for t in items]
    try:
        result = np.concatenate(arrays, axis=norm_axis)
    except ValueError as exc:
        raise ShapeError(
            f"Cannot concatenate tensors along axis {axis}: {exc}"
        ) from exc
    sizes = tuple(arr.shape[norm_axis] for arr in arrays)
    req_flags = tuple(t.requires_grad for t in items)
    return _attach(
        np.asarray(result, dtype=target),
        "concatenate",
        tuple(items),
        (sizes, norm_axis, req_flags),
        bwd.concatenate_backward,
    )


def stack(tensors: Sequence[TensorInput], axis: int = 0) -> Tensor:
    """Join a sequence of tensors along a new axis."""
    if not tensors:
        raise ShapeError("stack requires at least one tensor.")
    items = [_as_tensor(t) for t in tensors]
    norm_axis = _normalize_axis(axis, items[0].ndim + 1)
    target = _promote_sequence_dtype(items)
    arrays = [t._data.astype(target, copy=False) for t in items]
    try:
        result = np.stack(arrays, axis=norm_axis)
    except ValueError as exc:
        raise ShapeError(f"Cannot stack tensors along axis {axis}: {exc}") from exc
    req_flags = tuple(t.requires_grad for t in items)
    return _attach(
        np.asarray(result, dtype=target),
        "stack",
        tuple(items),
        (norm_axis, req_flags),
        bwd.stack_backward,
    )


def split(
    a: TensorInput,
    indices_or_sections: int | Sequence[int],
    axis: int = 0,
) -> tuple[Tensor, ...]:
    """Split a tensor into multiple sub-tensors along ``axis``."""
    ta = _as_tensor(a)
    norm_axis = _normalize_axis(axis, ta.ndim)
    try:
        parts = np.split(ta._data, indices_or_sections, axis=norm_axis)
    except ValueError as exc:
        raise ShapeError(
            f"Cannot split tensor of shape {ta.shape} along axis {axis}: {exc}"
        ) from exc
    outputs: list[Tensor] = []
    start = 0
    for part in parts:
        end = start + part.shape[norm_axis]
        out_t = _attach(
            part.copy(),
            "split",
            (ta,),
            (ta.shape, norm_axis, start, end, ta.dtype),
            bwd.split_backward,
        )
        outputs.append(out_t)
        start = end
    return builtins.tuple(outputs)
