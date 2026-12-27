"""Data type conventions and promotion rules for TENSORIX."""

from __future__ import annotations

import numpy as np

from tensorix.exceptions import DTypeError

__all__ = [
    "BOOL",
    "FLOAT32",
    "FLOAT64",
    "INT32",
    "INT64",
    "SUPPORTED_BOOL_DTYPES",
    "SUPPORTED_DTYPES",
    "SUPPORTED_FLOAT_DTYPES",
    "SUPPORTED_INT_DTYPES",
    "DTypeLike",
    "is_boolean_dtype",
    "is_floating_dtype",
    "is_integer_dtype",
    "promote_dtypes",
    "resolve_dtype",
]

type DTypeLike = (
    str | type[np.generic] | np.dtype[np.generic] | type[bool | int | float]
)

FLOAT32: np.dtype[np.float32] = np.dtype(np.float32)
FLOAT64: np.dtype[np.float64] = np.dtype(np.float64)
INT32: np.dtype[np.int32] = np.dtype(np.int32)
INT64: np.dtype[np.int64] = np.dtype(np.int64)
BOOL: np.dtype[np.bool_] = np.dtype(np.bool_)

SUPPORTED_FLOAT_DTYPES: tuple[np.dtype[np.generic], ...] = (FLOAT32, FLOAT64)
SUPPORTED_INT_DTYPES: tuple[np.dtype[np.generic], ...] = (INT32, INT64)
SUPPORTED_BOOL_DTYPES: tuple[np.dtype[np.generic], ...] = (BOOL,)
SUPPORTED_DTYPES: tuple[np.dtype[np.generic], ...] = (
    *SUPPORTED_FLOAT_DTYPES,
    *SUPPORTED_INT_DTYPES,
    *SUPPORTED_BOOL_DTYPES,
)

_CANONICAL_NAME_MAP: dict[str, np.dtype[np.generic]] = {
    "float32": FLOAT32,
    "f32": FLOAT32,
    "float": FLOAT32,
    "float64": FLOAT64,
    "f64": FLOAT64,
    "double": FLOAT64,
    "int32": INT32,
    "i32": INT32,
    "int64": INT64,
    "i64": INT64,
    "int": INT64,
    "bool": BOOL,
    "boolean": BOOL,
}

_SUPPORTED_SET: frozenset[np.dtype[np.generic]] = frozenset(SUPPORTED_DTYPES)


def resolve_dtype(dtype: DTypeLike) -> np.dtype[np.generic]:
    """Resolve a dtype specifier to a supported canonical NumPy dtype.

    Parameters
    ----------
    dtype:
        String alias, Python scalar type, NumPy scalar type, or ``np.dtype``.

    Returns
    -------
    np.dtype[np.generic]
        The canonical supported NumPy dtype.

    Raises
    ------
    DTypeError
        If ``dtype`` cannot be resolved or is not supported by TENSORIX.
    """
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key in _CANONICAL_NAME_MAP:
            return _CANONICAL_NAME_MAP[key]
        raise DTypeError(
            f"Unsupported dtype string {dtype!r}. "
            f"Supported dtypes: {', '.join(d.name for d in SUPPORTED_DTYPES)}."
        )

    if dtype is float:
        return FLOAT32
    if dtype is int:
        return INT64
    if dtype is bool:
        return BOOL

    try:
        resolved: np.dtype[np.generic] = np.dtype(dtype)
    except TypeError as exc:
        raise DTypeError(f"Cannot interpret {dtype!r} as a TENSORIX dtype.") from exc

    if resolved not in _SUPPORTED_SET:
        raise DTypeError(
            f"Unsupported dtype {resolved.name!r}. "
            f"Supported dtypes: {', '.join(d.name for d in SUPPORTED_DTYPES)}."
        )
    return resolved


def is_floating_dtype(dtype: DTypeLike) -> bool:
    """Return ``True`` if ``dtype`` is a supported floating-point dtype."""
    return resolve_dtype(dtype) in SUPPORTED_FLOAT_DTYPES


def is_integer_dtype(dtype: DTypeLike) -> bool:
    """Return ``True`` if ``dtype`` is a supported integer dtype."""
    return resolve_dtype(dtype) in SUPPORTED_INT_DTYPES


def is_boolean_dtype(dtype: DTypeLike) -> bool:
    """Return ``True`` if ``dtype`` is the supported boolean dtype."""
    return resolve_dtype(dtype) in SUPPORTED_BOOL_DTYPES


def promote_dtypes(dtype_a: DTypeLike, dtype_b: DTypeLike) -> np.dtype[np.generic]:
    """Return the promoted dtype for two supported TENSORIX dtypes.

    Promotion follows a predictable total ordering:
    ``bool < int32 < int64 < float32 < float64``, with mixed
    ``int64`` + ``float32`` promoting to ``float64`` to preserve precision.
    """
    a = resolve_dtype(dtype_a)
    b = resolve_dtype(dtype_b)
    if a == b:
        return a

    pair = frozenset((a, b))
    if pair == frozenset((INT64, FLOAT32)):
        return FLOAT64
    if FLOAT64 in pair:
        return FLOAT64
    if FLOAT32 in pair:
        return FLOAT32
    if INT64 in pair:
        return INT64
    return INT32
