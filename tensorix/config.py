"""Global runtime configuration for TENSORIX."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Final

import numpy as np

from tensorix.dtypes import (
    BOOL,
    FLOAT32,
    INT64,
    DTypeLike,
    is_boolean_dtype,
    is_floating_dtype,
    is_integer_dtype,
    resolve_dtype,
)
from tensorix.exceptions import ConfigurationError, DeviceError

__all__ = [
    "SUPPORTED_DEVICES",
    "VALID_LOG_LEVELS",
    "TensorixConfig",
    "config_context",
    "configure",
    "get_config",
    "reset_config",
]

SUPPORTED_DEVICES: Final[tuple[str, ...]] = ("cpu",)
VALID_LOG_LEVELS: Final[tuple[str, ...]] = (
    "DEBUG",
    "INFO",
    "WARNING",
    "ERROR",
    "CRITICAL",
)


@dataclass(frozen=True, slots=True)
class TensorixConfig:
    """Immutable configuration snapshot for TENSORIX."""

    default_float_dtype: np.dtype[np.generic] = FLOAT32
    default_int_dtype: np.dtype[np.generic] = INT64
    default_bool_dtype: np.dtype[np.generic] = BOOL
    default_device: str = "cpu"
    deterministic_mode: bool = False
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if not is_floating_dtype(self.default_float_dtype):
            raise ConfigurationError(
                f"default_float_dtype must be a floating-point dtype, "
                f"got {self.default_float_dtype!r}."
            )
        if not is_integer_dtype(self.default_int_dtype):
            raise ConfigurationError(
                f"default_int_dtype must be an integer dtype, "
                f"got {self.default_int_dtype!r}."
            )
        if not is_boolean_dtype(self.default_bool_dtype):
            raise ConfigurationError(
                f"default_bool_dtype must be bool, got {self.default_bool_dtype!r}."
            )
        if self.default_device not in SUPPORTED_DEVICES:
            raise DeviceError(
                f"Unsupported device {self.default_device!r}. "
                f"TENSORIX v1.0.0 supports only: {', '.join(SUPPORTED_DEVICES)}."
            )
        if not isinstance(self.deterministic_mode, bool):
            raise ConfigurationError("deterministic_mode must be a bool.")
        normalized_level = self.log_level.upper()
        if normalized_level not in VALID_LOG_LEVELS:
            raise ConfigurationError(
                f"Invalid log_level {self.log_level!r}. "
                f"Expected one of: {', '.join(VALID_LOG_LEVELS)}."
            )
        object.__setattr__(self, "log_level", normalized_level)


_DEFAULT_CONFIG: Final[TensorixConfig] = TensorixConfig()
_current_config: TensorixConfig = _DEFAULT_CONFIG


def get_config() -> TensorixConfig:
    """Return the active immutable TENSORIX configuration snapshot."""
    return _current_config


def configure(
    *,
    default_float_dtype: DTypeLike | None = None,
    default_int_dtype: DTypeLike | None = None,
    default_bool_dtype: DTypeLike | None = None,
    default_device: str | None = None,
    deterministic_mode: bool | None = None,
    log_level: str | None = None,
) -> TensorixConfig:
    """Update the active TENSORIX configuration and return the new snapshot."""
    global _current_config

    updates: dict[str, object] = {}
    if default_float_dtype is not None:
        updates["default_float_dtype"] = resolve_dtype(default_float_dtype)
    if default_int_dtype is not None:
        updates["default_int_dtype"] = resolve_dtype(default_int_dtype)
    if default_bool_dtype is not None:
        updates["default_bool_dtype"] = resolve_dtype(default_bool_dtype)
    if default_device is not None:
        updates["default_device"] = default_device
    if deterministic_mode is not None:
        updates["deterministic_mode"] = deterministic_mode
    if log_level is not None:
        updates["log_level"] = log_level

    new_config = replace(_current_config, **updates)  # type: ignore[arg-type]
    _current_config = new_config
    return new_config


def reset_config() -> TensorixConfig:
    """Reset the active TENSORIX configuration back to framework defaults."""
    global _current_config
    _current_config = _DEFAULT_CONFIG
    return _current_config


@contextmanager
def config_context(
    *,
    default_float_dtype: DTypeLike | None = None,
    default_int_dtype: DTypeLike | None = None,
    default_bool_dtype: DTypeLike | None = None,
    default_device: str | None = None,
    deterministic_mode: bool | None = None,
    log_level: str | None = None,
) -> Iterator[TensorixConfig]:
    """Temporarily override TENSORIX configuration within a ``with`` block."""
    global _current_config
    previous = _current_config
    try:
        yield configure(
            default_float_dtype=default_float_dtype,
            default_int_dtype=default_int_dtype,
            default_bool_dtype=default_bool_dtype,
            default_device=default_device,
            deterministic_mode=deterministic_mode,
            log_level=log_level,
        )
    finally:
        _current_config = previous
