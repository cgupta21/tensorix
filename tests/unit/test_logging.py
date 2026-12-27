"""Unit tests for structured logging utilities."""

from __future__ import annotations

import io
import json
import logging

import pytest

from tensorix.exceptions import ConfigurationError
from tensorix.utils.logging import LOGGER_NAME, configure_logging, get_logger


@pytest.fixture(autouse=True)
def _cleanup_tensorix_logger() -> None:
    logger = logging.getLogger(LOGGER_NAME)
    previous_handlers = list(logger.handlers)
    previous_level = logger.level
    previous_propagate = logger.propagate
    yield
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    for handler in previous_handlers:
        logger.addHandler(handler)
    logger.setLevel(previous_level)
    logger.propagate = previous_propagate


@pytest.mark.unit
def test_get_logger_scoping() -> None:
    assert get_logger().name == LOGGER_NAME
    assert get_logger(LOGGER_NAME).name == LOGGER_NAME
    assert get_logger("tensorix.nn").name == "tensorix.nn"
    assert get_logger("optim").name == "tensorix.optim"


@pytest.mark.unit
def test_configure_logging_structured_json_output() -> None:
    buffer = io.StringIO()
    configure_logging(level="DEBUG", stream=buffer, structured=True)
    logger = get_logger("tests")
    logger.info("foundation ready", extra={"phase": 1})

    line = buffer.getvalue().strip()
    payload = json.loads(line)
    assert payload["level"] == "INFO"
    assert payload["logger"] == "tensorix.tests"
    assert payload["message"] == "foundation ready"
    assert payload["context"] == {"phase": 1}
    assert "timestamp" in payload


@pytest.mark.unit
def test_configure_logging_structured_exception_field() -> None:
    buffer = io.StringIO()
    configure_logging(level="ERROR", stream=buffer, structured=True)
    logger = get_logger("tests")
    try:
        raise ValueError("sample failure")
    except ValueError:
        logger.exception("caught error")

    payload = json.loads(buffer.getvalue().strip())
    assert payload["level"] == "ERROR"
    assert "ValueError: sample failure" in payload["exception"]


@pytest.mark.unit
def test_configure_logging_plain_format_and_int_level() -> None:
    buffer = io.StringIO()
    configure_logging(level=logging.WARNING, stream=buffer, structured=False)
    logger = get_logger("tests")
    logger.info("ignored")
    logger.warning("shown")

    output = buffer.getvalue()
    assert "ignored" not in output
    assert "WARNING [tensorix.tests] shown" in output


@pytest.mark.unit
@pytest.mark.parametrize("bad_level", ["TRACE", True, False])
def test_configure_logging_invalid_level(bad_level: object) -> None:
    with pytest.raises(ConfigurationError):
        configure_logging(level=bad_level)  # type: ignore[arg-type]
