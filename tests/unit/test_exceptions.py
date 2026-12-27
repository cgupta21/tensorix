"""Unit tests for TENSORIX exception hierarchy."""

from __future__ import annotations

import pytest

from tensorix.exceptions import (
    AutogradError,
    ConfigurationError,
    DeviceError,
    DTypeError,
    NumericalError,
    SerializationError,
    ShapeError,
    TensorixError,
)

EXCEPTION_CLASSES = (
    ConfigurationError,
    DTypeError,
    ShapeError,
    DeviceError,
    AutogradError,
    NumericalError,
    SerializationError,
)


@pytest.mark.unit
@pytest.mark.parametrize("exc_cls", EXCEPTION_CLASSES)
def test_exception_inherits_from_base(exc_cls: type[TensorixError]) -> None:
    assert issubclass(exc_cls, TensorixError)
    assert issubclass(exc_cls, Exception)


@pytest.mark.unit
@pytest.mark.parametrize("exc_cls", EXCEPTION_CLASSES)
def test_exception_preserves_message(exc_cls: type[TensorixError]) -> None:
    msg = f"error from {exc_cls.__name__}"
    err = exc_cls(msg)
    assert str(err) == msg
