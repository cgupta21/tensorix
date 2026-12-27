"""Unit tests for TENSORIX dtype conventions and promotion rules."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tensorix.dtypes import (
    BOOL,
    FLOAT32,
    FLOAT64,
    INT32,
    INT64,
    SUPPORTED_DTYPES,
    is_boolean_dtype,
    is_floating_dtype,
    is_integer_dtype,
    promote_dtypes,
    resolve_dtype,
)
from tensorix.exceptions import DTypeError


@pytest.mark.unit
@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("float32", FLOAT32),
        ("f32", FLOAT32),
        ("float", FLOAT32),
        (float, FLOAT32),
        (np.float32, FLOAT32),
        ("float64", FLOAT64),
        ("double", FLOAT64),
        (np.float64, FLOAT64),
        ("int32", INT32),
        ("i32", INT32),
        (np.int32, INT32),
        ("int64", INT64),
        ("int", INT64),
        (int, INT64),
        (np.int64, INT64),
        ("bool", BOOL),
        ("boolean", BOOL),
        (bool, BOOL),
        (np.bool_, BOOL),
    ],
)
def test_resolve_dtype_valid_specs(
    spec: str | type[np.generic] | type[bool | int | float],
    expected: np.dtype[np.generic],
) -> None:
    assert resolve_dtype(spec) == expected


@pytest.mark.unit
@pytest.mark.parametrize("bad_spec", ["complex64", "float16", "uint8", np.complex128])
def test_resolve_dtype_rejects_unsupported(
    bad_spec: str | type[np.generic],
) -> None:
    with pytest.raises(DTypeError):
        resolve_dtype(bad_spec)


@pytest.mark.unit
def test_resolve_dtype_rejects_non_dtype_object() -> None:
    with pytest.raises(DTypeError):
        resolve_dtype(object())  # type: ignore[arg-type]


@pytest.mark.unit
def test_dtype_category_predicates() -> None:
    assert is_floating_dtype(FLOAT32) is True
    assert is_floating_dtype(FLOAT64) is True
    assert is_floating_dtype(INT32) is False
    assert is_integer_dtype(INT32) is True
    assert is_integer_dtype(INT64) is True
    assert is_integer_dtype(BOOL) is False
    assert is_boolean_dtype(BOOL) is True
    assert is_boolean_dtype(INT64) is False


@pytest.mark.unit
@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (BOOL, BOOL, BOOL),
        (BOOL, INT32, INT32),
        (INT32, INT64, INT64),
        (INT32, FLOAT32, FLOAT32),
        (INT64, FLOAT32, FLOAT64),
        (FLOAT32, FLOAT64, FLOAT64),
    ],
)
def test_promote_dtypes_rules(
    a: np.dtype[np.generic],
    b: np.dtype[np.generic],
    expected: np.dtype[np.generic],
) -> None:
    assert promote_dtypes(a, b) == expected
    assert promote_dtypes(b, a) == expected


@pytest.mark.unit
@given(
    a=st.sampled_from(SUPPORTED_DTYPES),
    b=st.sampled_from(SUPPORTED_DTYPES),
)
def test_promote_dtypes_properties(
    a: np.dtype[np.generic],
    b: np.dtype[np.generic],
) -> None:
    assert promote_dtypes(a, a) == a
    assert promote_dtypes(a, b) == promote_dtypes(b, a)
    assert promote_dtypes(a, b) in SUPPORTED_DTYPES
