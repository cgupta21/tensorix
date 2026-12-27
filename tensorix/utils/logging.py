"""Structured logging utilities without global import side effects."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Final, TextIO

from tensorix.config import VALID_LOG_LEVELS
from tensorix.exceptions import ConfigurationError

__all__ = [
    "LOGGER_NAME",
    "StructuredFormatter",
    "configure_logging",
    "get_logger",
]

LOGGER_NAME: Final[str] = "tensorix"

_RESERVED_RECORD_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


class StructuredFormatter(logging.Formatter):
    """JSON line formatter for structured TENSORIX log records."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extras = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _RESERVED_RECORD_ATTRS and not key.startswith("_")
        }
        if extras:
            payload["context"] = extras
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def _normalize_level(level: str | int) -> int:
    if isinstance(level, bool):
        raise ConfigurationError(f"Invalid log level: {level!r}.")
    if isinstance(level, int):
        return level
    normalized = level.upper()
    if normalized not in VALID_LOG_LEVELS:
        raise ConfigurationError(
            f"Invalid log level {level!r}. "
            f"Expected one of: {', '.join(VALID_LOG_LEVELS)}."
        )
    return int(getattr(logging, normalized))


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger scoped under the ``tensorix`` hierarchy.

    No stream handlers are attached automatically; callers control output via
    standard ``logging`` configuration or :func:`configure_logging`.
    """
    if name is None or name == LOGGER_NAME:
        return logging.getLogger(LOGGER_NAME)
    if name.startswith(f"{LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


def configure_logging(
    *,
    level: str | int = "INFO",
    stream: TextIO | None = None,
    structured: bool = True,
    replace_handlers: bool = True,
) -> logging.Logger:
    """Explicitly attach a handler to the root ``tensorix`` logger."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(_normalize_level(level))

    if replace_handlers:
        for existing in list(logger.handlers):
            logger.removeHandler(existing)

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    if structured:
        handler.setFormatter(StructuredFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )
    logger.addHandler(handler)
    logger.propagate = False
    return logger
