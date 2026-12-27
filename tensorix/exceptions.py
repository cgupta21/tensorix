"""Framework-specific exception hierarchy for TENSORIX."""

from __future__ import annotations

__all__ = [
    "AutogradError",
    "ConfigurationError",
    "DTypeError",
    "DeviceError",
    "NumericalError",
    "SerializationError",
    "ShapeError",
    "TensorixError",
]


class TensorixError(Exception):
    """Base exception for all TENSORIX errors."""


class ConfigurationError(TensorixError):
    """Raised when framework configuration or runtime settings are invalid."""


class DTypeError(TensorixError):
    """Raised when an unsupported or incompatible dtype is supplied."""


class ShapeError(TensorixError):
    """Raised when tensor shapes are invalid or incompatible for an operation."""


class DeviceError(TensorixError):
    """Raised when an unsupported or mismatched execution device is requested."""


class AutogradError(TensorixError):
    """Raised when reverse-mode autograd encounters an invalid state."""


class NumericalError(TensorixError):
    """Raised when numerical instability such as NaN or Inf violates a contract."""


class SerializationError(TensorixError):
    """Raised when saving or loading framework artifacts fails validation."""
