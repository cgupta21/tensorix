"""Tensor factory and random creation routines for TENSORIX."""

from __future__ import annotations

from typing import Any

import numpy as np

from tensorix.config import get_config
from tensorix.core.tensor import Tensor, TensorInput, _validate_device
from tensorix.dtypes import DTypeLike, is_integer_dtype, resolve_dtype
from tensorix.exceptions import ConfigurationError, DTypeError, ShapeError
from tensorix.utils.random import get_generator

__all__ = [
    "arange",
    "empty",
    "eye",
    "full",
    "full_like",
    "linspace",
    "ones",
    "ones_like",
    "rand",
    "randint",
    "randn",
    "tensor",
    "zeros",
    "zeros_like",
]


def _normalize_shape(shape: tuple[int, ...] | int) -> tuple[int, ...]:
    dims = (shape,) if isinstance(shape, int) else shape
    normalized: list[int] = []
    for dim in dims:
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise ShapeError(f"Shape dimensions must be integers, got {dim!r}.")
        if dim < 0:
            raise ShapeError(f"Shape dimensions must be non-negative, got {dim}.")
        normalized.append(dim)
    return tuple(normalized)


def _unpack_shape_args(shape: tuple[int | tuple[int, ...], ...]) -> tuple[int, ...]:
    if len(shape) == 1 and isinstance(shape[0], tuple):
        return _normalize_shape(shape[0])
    return _normalize_shape(shape)  # type: ignore[arg-type]


def _resolve_float_default(dtype: DTypeLike | None) -> np.dtype[np.generic]:
    return (
        resolve_dtype(dtype) if dtype is not None else get_config().default_float_dtype
    )


def _resolve_int_default(dtype: DTypeLike | None) -> np.dtype[np.generic]:
    resolved = (
        resolve_dtype(dtype) if dtype is not None else get_config().default_int_dtype
    )
    if not is_integer_dtype(resolved):
        raise DTypeError(f"randint requires an integer dtype, got {resolved.name!r}.")
    return resolved


def _resolve_generator(generator: np.random.Generator | None) -> np.random.Generator:
    return get_generator() if generator is None else generator


def tensor(
    data: TensorInput,
    *,
    dtype: DTypeLike | None = None,
    device: str | None = None,
    copy: bool = True,
    requires_grad: bool = False,
) -> Tensor:
    """Create a ``Tensor`` from Python scalars, sequences, NumPy arrays, or Tensors."""
    return Tensor(
        data, dtype=dtype, device=device, copy=copy, requires_grad=requires_grad
    )


def zeros(
    *shape: int | tuple[int, ...],
    dtype: DTypeLike | None = None,
    device: str | None = None,
    requires_grad: bool = False,
) -> Tensor:
    """Create a tensor filled with zeros."""
    resolved_shape = _unpack_shape_args(shape)
    resolved_dtype = _resolve_float_default(dtype)
    resolved_device = _validate_device(device)
    if requires_grad and not np.issubdtype(resolved_dtype, np.floating):
        raise DTypeError(
            f"Only floating-point tensors may require gradients, "
            f"got {resolved_dtype.name!r}."
        )
    return Tensor._from_validated_ndarray(
        np.zeros(resolved_shape, dtype=resolved_dtype),
        device=resolved_device,
        requires_grad=requires_grad,
    )


def ones(
    *shape: int | tuple[int, ...],
    dtype: DTypeLike | None = None,
    device: str | None = None,
    requires_grad: bool = False,
) -> Tensor:
    """Create a tensor filled with ones."""
    resolved_shape = _unpack_shape_args(shape)
    resolved_dtype = _resolve_float_default(dtype)
    resolved_device = _validate_device(device)
    if requires_grad and not np.issubdtype(resolved_dtype, np.floating):
        raise DTypeError(
            f"Only floating-point tensors may require gradients, "
            f"got {resolved_dtype.name!r}."
        )
    return Tensor._from_validated_ndarray(
        np.ones(resolved_shape, dtype=resolved_dtype),
        device=resolved_device,
        requires_grad=requires_grad,
    )


def empty(
    *shape: int | tuple[int, ...],
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> Tensor:
    """Create a tensor with uninitialized memory."""
    resolved_shape = _unpack_shape_args(shape)
    resolved_dtype = _resolve_float_default(dtype)
    resolved_device = _validate_device(device)
    return Tensor._from_validated_ndarray(
        np.empty(resolved_shape, dtype=resolved_dtype),
        device=resolved_device,
    )


def full(
    shape: tuple[int, ...] | int,
    fill_value: bool | int | float,
    *,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> Tensor:
    """Create a tensor filled with ``fill_value``."""
    resolved_shape = _normalize_shape(shape)
    if dtype is not None:
        resolved_dtype = resolve_dtype(dtype)
    elif isinstance(fill_value, bool):
        resolved_dtype = get_config().default_bool_dtype
    elif isinstance(fill_value, int):
        resolved_dtype = get_config().default_int_dtype
    else:
        resolved_dtype = get_config().default_float_dtype
    resolved_device = _validate_device(device)
    return Tensor._from_validated_ndarray(
        np.full(resolved_shape, fill_value, dtype=resolved_dtype),
        device=resolved_device,
    )


def zeros_like(
    other: Tensor,
    *,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> Tensor:
    """Create a zero tensor with the same shape (and default dtype) as ``other``."""
    resolved_dtype = resolve_dtype(dtype) if dtype is not None else other.dtype
    resolved_device = other.device if device is None else _validate_device(device)
    return Tensor._from_validated_ndarray(
        np.zeros(other.shape, dtype=resolved_dtype),
        device=resolved_device,
    )


def ones_like(
    other: Tensor,
    *,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> Tensor:
    """Create a ones tensor with the same shape (and default dtype) as ``other``."""
    resolved_dtype = resolve_dtype(dtype) if dtype is not None else other.dtype
    resolved_device = other.device if device is None else _validate_device(device)
    return Tensor._from_validated_ndarray(
        np.ones(other.shape, dtype=resolved_dtype),
        device=resolved_device,
    )


def full_like(
    other: Tensor,
    fill_value: bool | int | float,
    *,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> Tensor:
    """Create a tensor filled with ``fill_value`` matching ``other``'s shape."""
    resolved_dtype = resolve_dtype(dtype) if dtype is not None else other.dtype
    resolved_device = other.device if device is None else _validate_device(device)
    return Tensor._from_validated_ndarray(
        np.full(other.shape, fill_value, dtype=resolved_dtype),
        device=resolved_device,
    )


def eye(
    n: int,
    m: int | None = None,
    *,
    k: int = 0,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> Tensor:
    """Create a 2-D tensor with ones on the ``k``-th diagonal and zeros elsewhere."""
    rows = _normalize_shape(n)[0]
    cols = rows if m is None else _normalize_shape(m)[0]
    resolved_dtype = _resolve_float_default(dtype)
    resolved_device = _validate_device(device)
    return Tensor._from_validated_ndarray(
        np.eye(rows, cols, k=k, dtype=resolved_dtype),
        device=resolved_device,
    )


def arange(
    start: int | float,
    stop: int | float | None = None,
    step: int | float = 1,
    *,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> Tensor:
    """Create a 1-D tensor with evenly spaced values within a given interval."""
    if step == 0:
        raise ConfigurationError("arange step must be non-zero.")
    resolved_device = _validate_device(device)

    actual_start: int | float = 0 if stop is None else start
    actual_stop: int | float = start if stop is None else stop

    if dtype is not None:
        resolved_dtype = resolve_dtype(dtype)
    elif any(isinstance(v, float) for v in (actual_start, actual_stop, step)):
        resolved_dtype = get_config().default_float_dtype
    else:
        resolved_dtype = get_config().default_int_dtype

    arr: np.ndarray[Any, Any] = np.arange(
        actual_start, actual_stop, step, dtype=resolved_dtype
    )
    return Tensor._from_validated_ndarray(arr, device=resolved_device)


def linspace(
    start: int | float,
    stop: int | float,
    num: int = 50,
    *,
    endpoint: bool = True,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> Tensor:
    """Create a 1-D tensor with ``num`` evenly spaced values over an interval."""
    if isinstance(num, bool) or not isinstance(num, int) or num < 0:
        raise ShapeError(f"linspace num must be a non-negative integer, got {num!r}.")
    resolved_dtype = _resolve_float_default(dtype)
    resolved_device = _validate_device(device)
    arr: np.ndarray[Any, Any] = np.linspace(
        start, stop, num, endpoint=endpoint, dtype=resolved_dtype
    )
    return Tensor._from_validated_ndarray(arr, device=resolved_device)


def rand(
    *shape: int | tuple[int, ...],
    dtype: DTypeLike | None = None,
    device: str | None = None,
    generator: np.random.Generator | None = None,
) -> Tensor:
    """Create a tensor with samples drawn uniformly from ``[0, 1)``."""
    resolved_shape = _unpack_shape_args(shape)
    resolved_dtype = _resolve_float_default(dtype)
    resolved_device = _validate_device(device)
    rng = _resolve_generator(generator)
    if not np.issubdtype(resolved_dtype, np.floating):
        raise DTypeError(
            f"rand requires a floating-point dtype, got {resolved_dtype.name!r}."
        )
    samples = rng.random(resolved_shape, dtype=resolved_dtype)  # type: ignore[arg-type]
    return Tensor._from_validated_ndarray(
        np.asarray(samples, dtype=resolved_dtype),
        device=resolved_device,
    )


def randn(
    *shape: int | tuple[int, ...],
    dtype: DTypeLike | None = None,
    device: str | None = None,
    generator: np.random.Generator | None = None,
    requires_grad: bool = False,
) -> Tensor:
    """Create a tensor with samples drawn from the standard normal distribution."""
    resolved_shape = _unpack_shape_args(shape)
    resolved_dtype = _resolve_float_default(dtype)
    resolved_device = _validate_device(device)
    rng = _resolve_generator(generator)
    if not np.issubdtype(resolved_dtype, np.floating):
        raise DTypeError(
            f"randn requires a floating-point dtype, got {resolved_dtype.name!r}."
        )
    samples = rng.standard_normal(resolved_shape, dtype=resolved_dtype)  # type: ignore[arg-type]
    return Tensor._from_validated_ndarray(
        np.asarray(samples, dtype=resolved_dtype),
        device=resolved_device,
        requires_grad=requires_grad,
    )


def randint(
    low: int,
    high: int | None = None,
    shape: tuple[int, ...] | int = (),
    *,
    dtype: DTypeLike | None = None,
    device: str | None = None,
    generator: np.random.Generator | None = None,
) -> Tensor:
    """Create a tensor with random integers from ``[low, high)``."""
    if isinstance(low, bool) or not isinstance(low, int):
        raise ConfigurationError(f"randint low must be an integer, got {low!r}.")
    if high is not None and (isinstance(high, bool) or not isinstance(high, int)):
        raise ConfigurationError(f"randint high must be an integer, got {high!r}.")
    actual_low = 0 if high is None else low
    actual_high = low if high is None else high
    if actual_low >= actual_high:
        raise ConfigurationError(
            f"randint requires low < high, got low={actual_low}, high={actual_high}."
        )

    resolved_shape = _normalize_shape(shape)
    resolved_dtype = _resolve_int_default(dtype)
    resolved_device = _validate_device(device)
    rng = _resolve_generator(generator)
    samples = rng.integers(
        actual_low,
        actual_high,
        size=resolved_shape,
        dtype=resolved_dtype,
    )
    return Tensor._from_validated_ndarray(
        np.asarray(samples, dtype=resolved_dtype),
        device=resolved_device,
    )
