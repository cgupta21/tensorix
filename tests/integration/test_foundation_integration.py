"""Integration tests exercising the Phase 01 foundation end to end."""

from __future__ import annotations

import io
import json
import logging

import numpy as np
import pytest

import tensorix
from tensorix.utils.logging import LOGGER_NAME


@pytest.mark.integration
def test_foundation_configuration_seeding_and_logging_flow() -> None:
    stream = io.StringIO()
    root_logger = logging.getLogger(LOGGER_NAME)
    previous_handlers = list(root_logger.handlers)
    try:
        with tensorix.config_context(
            default_float_dtype="float64",
            deterministic_mode=True,
            log_level="INFO",
        ):
            cfg = tensorix.get_config()
            assert cfg.default_float_dtype == tensorix.FLOAT64
            assert cfg.default_device == "cpu"

            tensorix.configure_logging(level=cfg.log_level, stream=stream)
            logger = tensorix.get_logger("integration")

            with tensorix.seed_context(2026) as gen:
                values_a = gen.normal(size=4).astype(cfg.default_float_dtype)
            values_b = (
                tensorix.create_generator(2026)
                .normal(size=4)
                .astype(cfg.default_float_dtype)
            )
            np.testing.assert_array_equal(values_a, values_b)

            logger.info("foundation check passed", extra={"dtype": str(values_a.dtype)})

        payload = json.loads(stream.getvalue().strip())
        assert payload["message"] == "foundation check passed"
        assert payload["context"]["dtype"] == "float64"
        assert tensorix.get_config().default_float_dtype == tensorix.FLOAT32
    finally:
        for handler in list(root_logger.handlers):
            root_logger.removeHandler(handler)
        for handler in previous_handlers:
            root_logger.addHandler(handler)
        tensorix.reset_config()
