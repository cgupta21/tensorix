"""Unit tests for global configuration management."""

from __future__ import annotations

import pytest

from tensorix.config import (
    TensorixConfig,
    config_context,
    configure,
    get_config,
    reset_config,
)
from tensorix.dtypes import BOOL, FLOAT32, FLOAT64, INT32, INT64
from tensorix.exceptions import ConfigurationError, DeviceError


@pytest.fixture(autouse=True)
def _restore_config() -> None:
    reset_config()


@pytest.mark.unit
def test_default_config_values() -> None:
    cfg = get_config()
    assert cfg.default_float_dtype == FLOAT32
    assert cfg.default_int_dtype == INT64
    assert cfg.default_bool_dtype == BOOL
    assert cfg.default_device == "cpu"
    assert cfg.deterministic_mode is False
    assert cfg.log_level == "INFO"


@pytest.mark.unit
def test_configure_updates_and_reset_restores() -> None:
    updated = configure(
        default_float_dtype="float64",
        default_int_dtype="int32",
        default_bool_dtype="bool",
        default_device="cpu",
        deterministic_mode=True,
        log_level="debug",
    )
    assert updated == get_config()
    assert updated.default_float_dtype == FLOAT64
    assert updated.default_int_dtype == INT32
    assert updated.deterministic_mode is True
    assert updated.log_level == "DEBUG"

    restored = reset_config()
    assert restored.default_float_dtype == FLOAT32
    assert restored.default_int_dtype == INT64
    assert restored.deterministic_mode is False
    assert restored.log_level == "INFO"


@pytest.mark.unit
def test_config_is_immutable() -> None:
    cfg = get_config()
    with pytest.raises(AttributeError):
        cfg.deterministic_mode = True  # type: ignore[misc]


@pytest.mark.unit
def test_config_context_restores_on_exception() -> None:
    original = get_config()
    with (
        pytest.raises(RuntimeError, match="boom"),
        config_context(default_float_dtype="float64", deterministic_mode=True),
    ):
        assert get_config().default_float_dtype == FLOAT64
        assert get_config().deterministic_mode is True
        raise RuntimeError("boom")
    assert get_config() == original


@pytest.mark.unit
def test_config_validation_errors() -> None:
    with pytest.raises(ConfigurationError):
        TensorixConfig(default_float_dtype=INT32)
    with pytest.raises(ConfigurationError):
        TensorixConfig(default_int_dtype=FLOAT32)
    with pytest.raises(ConfigurationError):
        TensorixConfig(default_bool_dtype=INT32)
    with pytest.raises(DeviceError):
        TensorixConfig(default_device="cuda")
    with pytest.raises(ConfigurationError):
        TensorixConfig(deterministic_mode="yes")  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        TensorixConfig(log_level="VERBOSE")
