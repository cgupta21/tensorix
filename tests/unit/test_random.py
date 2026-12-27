"""Unit tests for deterministic NumPy random utilities."""

from __future__ import annotations

import numpy as np
import pytest

from tensorix.exceptions import ConfigurationError
from tensorix.utils.random import (
    create_generator,
    get_generator,
    get_seed,
    seed_context,
    set_seed,
)


@pytest.mark.unit
def test_set_seed_produces_reproducible_streams() -> None:
    g1 = set_seed(42)
    assert get_seed() == 42
    sample_1 = g1.normal(size=8)

    g2 = set_seed(42)
    sample_2 = g2.normal(size=8)

    np.testing.assert_array_equal(sample_1, sample_2)


@pytest.mark.unit
def test_create_generator_is_isolated() -> None:
    gen_a = create_generator(123)
    gen_b = create_generator(123)
    np.testing.assert_array_equal(gen_a.uniform(size=5), gen_b.uniform(size=5))

    unseeded = create_generator()
    assert isinstance(unseeded, np.random.Generator)


@pytest.mark.unit
def test_seed_context_restores_previous_state() -> None:
    set_seed(7)
    _ = get_generator().random(3)
    expected_next = create_generator(7)
    _ = expected_next.random(3)
    expected_after = expected_next.random(4)

    with seed_context(999) as ctx_gen:
        assert get_seed() == 999
        ctx_sample = ctx_gen.random(4)

    assert get_seed() == 7
    actual_after = get_generator().random(4)
    np.testing.assert_array_equal(actual_after, expected_after)

    fresh_999 = create_generator(999).random(4)
    np.testing.assert_array_equal(ctx_sample, fresh_999)


@pytest.mark.unit
@pytest.mark.parametrize("bad_seed", [-1, True, False, 1.5, "42"])
def test_invalid_seed_raises_configuration_error(bad_seed: object) -> None:
    with pytest.raises(ConfigurationError):
        set_seed(bad_seed)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        create_generator(bad_seed)  # type: ignore[arg-type]
