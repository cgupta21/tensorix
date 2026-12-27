"""Unit tests for package metadata, exports, and import hygiene."""

from __future__ import annotations

import logging
import subprocess
import sys

import pytest

import tensorix


@pytest.mark.unit
def test_version_matches_phase_11() -> None:
    assert tensorix.__version__ == "0.11.0.dev0"


@pytest.mark.unit
def test_public_all_symbols_exist() -> None:
    for symbol in tensorix.__all__:
        assert hasattr(tensorix, symbol), f"Missing exported symbol: {symbol}"


@pytest.mark.unit
def test_import_has_no_logging_or_io_side_effects() -> None:
    code = (
        "import logging, tensorix; "
        "logger = logging.getLogger('tensorix'); "
        "assert logger.handlers == [], f'unexpected handlers: {logger.handlers}'; "
        "assert tensorix.get_seed() is None"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


@pytest.mark.unit
def test_utils_logger_is_scoped_under_root() -> None:
    logger = tensorix.get_logger("core.tensor")
    assert isinstance(logger, logging.Logger)
    assert logger.name == "tensorix.core.tensor"
