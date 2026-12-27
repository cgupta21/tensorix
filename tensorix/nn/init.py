"""Deterministic parameter initialization utilities for TENSORIX."""

from __future__ import annotations

import math

import numpy as np

from tensorix.exceptions import ConfigurationError, DTypeError, ShapeError
from tensorix.nn.parameter import Parameter
from tensorix.utils.random import get_generator

__all__ = [
    "calculate_gain",
    "constant_",
    "kaiming_normal_",
    "kaiming_uniform_",
    "normal_",
    "ones_",
    "uniform_",
    "xavier_normal_",
    "xavier_uniform_",
    "zeros_",
]


def _validate_param(param: Parameter) -> None:
    if not isinstance(param, Parameter):
        raise DTypeError(
            f"Initializer expects a Parameter, got {type(param).__name__}."
        )
    if not np.issubdtype(param.dtype, np.floating):
        raise DTypeError(
            f"Initializer requires a float Parameter, got {param.dtype.name!r}."
        )


def _calculate_fan_in_and_fan_out(shape: tuple[int, ...]) -> tuple[int, int]:
    """Compute fan-in and fan-out for tensors of rank >= 2."""
    if len(shape) < 2:
        raise ShapeError(
            f"Fan in and fan out cannot be computed for shape with < 2 dims: {shape}."
        )
    num_output_fmaps = shape[0]
    num_input_fmaps = shape[1]
    receptive_field_size = 1
    if len(shape) > 2:
        for dim in shape[2:]:
            receptive_field_size *= dim
    fan_in = num_input_fmaps * receptive_field_size
    fan_out = num_output_fmaps * receptive_field_size
    return fan_in, fan_out


def calculate_gain(nonlinearity: str, param: float | None = None) -> float:
    """Return the recommended variance gain for the given nonlinearity."""
    linear_fns = {"linear", "conv1d", "conv2d", "conv3d", "identity"}
    key = nonlinearity.lower()
    if key in linear_fns or key == "sigmoid":
        return 1.0
    if key == "tanh":
        return 5.0 / 3.0
    if key == "relu":
        return math.sqrt(2.0)
    if key == "leaky_relu":
        slope = 0.01 if param is None else float(param)
        if not math.isfinite(slope):
            raise ConfigurationError(f"Invalid negative slope: {param!r}.")
        return math.sqrt(2.0 / (1.0 + slope * slope))
    raise ConfigurationError(f"Unsupported nonlinearity {nonlinearity!r}.")


def zeros_(param: Parameter) -> Parameter:
    """Fill ``param`` with zeros in-place while preserving identity."""
    _validate_param(param)
    return param.set_data(np.zeros(param.shape, dtype=param.dtype))


def ones_(param: Parameter) -> Parameter:
    """Fill ``param`` with ones in-place while preserving identity."""
    _validate_param(param)
    return param.set_data(np.ones(param.shape, dtype=param.dtype))


def constant_(param: Parameter, val: float) -> Parameter:
    """Fill ``param`` with a constant scalar value."""
    _validate_param(param)
    return param.set_data(np.full(param.shape, val, dtype=param.dtype))


def uniform_(
    param: Parameter,
    a: float = 0.0,
    b: float = 1.0,
    *,
    generator: np.random.Generator | None = None,
) -> Parameter:
    """Fill ``param`` with samples from ``Uniform(a, b)``."""
    _validate_param(param)
    if a > b:
        raise ConfigurationError(f"uniform_ requires a <= b, got a={a}, b={b}.")
    rng = get_generator() if generator is None else generator
    data = rng.uniform(a, b, size=param.shape).astype(param.dtype, copy=False)
    return param.set_data(data)


def normal_(
    param: Parameter,
    mean: float = 0.0,
    std: float = 1.0,
    *,
    generator: np.random.Generator | None = None,
) -> Parameter:
    """Fill ``param`` with samples from ``Normal(mean, std^2)``."""
    _validate_param(param)
    if std < 0.0:
        raise ConfigurationError(f"normal_ requires std >= 0, got std={std}.")
    rng = get_generator() if generator is None else generator
    data = rng.normal(mean, std, size=param.shape).astype(param.dtype, copy=False)
    return param.set_data(data)


def xavier_uniform_(
    param: Parameter,
    gain: float = 1.0,
    *,
    generator: np.random.Generator | None = None,
) -> Parameter:
    """Glorot/Xavier uniform initialization: ``U(-bound, bound)``."""
    _validate_param(param)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(param.shape)
    std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
    bound = math.sqrt(3.0) * std
    return uniform_(param, -bound, bound, generator=generator)


def xavier_normal_(
    param: Parameter,
    gain: float = 1.0,
    *,
    generator: np.random.Generator | None = None,
) -> Parameter:
    """Glorot/Xavier normal initialization: ``N(0, std^2)``."""
    _validate_param(param)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(param.shape)
    std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
    return normal_(param, 0.0, std, generator=generator)


def kaiming_uniform_(
    param: Parameter,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    *,
    generator: np.random.Generator | None = None,
) -> Parameter:
    """He/Kaiming uniform initialization."""
    _validate_param(param)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(param.shape)
    if mode == "fan_in":
        fan = fan_in
    elif mode == "fan_out":
        fan = fan_out
    else:
        raise ConfigurationError(
            f"Unsupported mode {mode!r}; expected 'fan_in' or 'fan_out'."
        )
    gain = calculate_gain(nonlinearity, a)
    std = gain / math.sqrt(fan)
    bound = math.sqrt(3.0) * std
    return uniform_(param, -bound, bound, generator=generator)


def kaiming_normal_(
    param: Parameter,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    *,
    generator: np.random.Generator | None = None,
) -> Parameter:
    """He/Kaiming normal initialization."""
    _validate_param(param)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(param.shape)
    if mode == "fan_in":
        fan = fan_in
    elif mode == "fan_out":
        fan = fan_out
    else:
        raise ConfigurationError(
            f"Unsupported mode {mode!r}; expected 'fan_in' or 'fan_out'."
        )
    gain = calculate_gain(nonlinearity, a)
    std = gain / math.sqrt(fan)
    return normal_(param, 0.0, std, generator=generator)
