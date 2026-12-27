"""Dense, utility, and activation neural network layers for TENSORIX."""

from __future__ import annotations

import math

import numpy as np

from tensorix.config import get_config
from tensorix.core.tensor import Tensor
from tensorix.dtypes import DTypeLike, resolve_dtype
from tensorix.exceptions import ConfigurationError, ShapeError
from tensorix.nn import functional as fn
from tensorix.nn import init
from tensorix.nn.module import Module
from tensorix.nn.parameter import Parameter

__all__ = [
    "GELU",
    "Flatten",
    "Identity",
    "LeakyReLU",
    "Linear",
    "LogSoftmax",
    "ReLU",
    "Sigmoid",
    "Softmax",
    "Tanh",
]


class Linear(Module):
    """Applies an affine transformation ``y = x @ W^T + b``."""

    in_features: int
    out_features: int
    weight: Parameter
    bias: Parameter | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        dtype: DTypeLike | None = None,
        generator: np.random.Generator | None = None,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ConfigurationError(
                f"in_features and out_features must be positive, "
                f"got in_features={in_features}, out_features={out_features}."
            )
        self.in_features = in_features
        self.out_features = out_features
        resolved_dtype = (
            resolve_dtype(dtype)
            if dtype is not None
            else get_config().default_float_dtype
        )

        self.weight = Parameter(
            np.empty((out_features, in_features), dtype=resolved_dtype),
            dtype=resolved_dtype,
        )
        init.kaiming_uniform_(self.weight, a=math.sqrt(5.0), generator=generator)

        if bias:
            bound = 1.0 / math.sqrt(in_features)
            self.bias = Parameter(
                np.empty((out_features,), dtype=resolved_dtype),
                dtype=resolved_dtype,
            )
            init.uniform_(self.bias, -bound, bound, generator=generator)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 1:
            raise ShapeError(
                f"Linear expects input with at least 1 dimension, got shape {x.shape}."
            )
        if x.shape[-1] != self.in_features:
            raise ShapeError(
                f"Linear expected last dimension {self.in_features}, "
                f"got shape {x.shape}."
            )
        out = x @ self.weight.transpose()
        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


class Flatten(Module):
    """Flattens a contiguous range of dimensions into a single dimension."""

    start_dim: int
    end_dim: int

    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 0:
            return x.reshape(1)
        start = self.start_dim if self.start_dim >= 0 else x.ndim + self.start_dim
        end = self.end_dim if self.end_dim >= 0 else x.ndim + self.end_dim
        if start < 0 or end >= x.ndim or start > end:
            raise ShapeError(
                f"Invalid flatten range ({self.start_dim}, {self.end_dim}) "
                f"for shape {x.shape}."
            )
        new_shape = (*x.shape[:start], -1, *x.shape[end + 1 :])
        return x.reshape(new_shape)

    def extra_repr(self) -> str:
        return f"start_dim={self.start_dim}, end_dim={self.end_dim}"


class Identity(Module):
    """Returns its input unchanged."""

    def forward(self, x: Tensor) -> Tensor:
        return x


class ReLU(Module):
    """Applies elementwise ReLU."""

    def forward(self, x: Tensor) -> Tensor:
        return fn.relu(x)


class LeakyReLU(Module):
    """Applies elementwise Leaky ReLU."""

    negative_slope: float

    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        self.negative_slope = float(negative_slope)

    def forward(self, x: Tensor) -> Tensor:
        return fn.leaky_relu(x, negative_slope=self.negative_slope)

    def extra_repr(self) -> str:
        return f"negative_slope={self.negative_slope}"


class Sigmoid(Module):
    """Applies elementwise numerically stable Sigmoid."""

    def forward(self, x: Tensor) -> Tensor:
        return fn.sigmoid(x)


class Tanh(Module):
    """Applies elementwise Tanh."""

    def forward(self, x: Tensor) -> Tensor:
        return fn.tanh(x)


class GELU(Module):
    """Applies elementwise GELU."""

    approximate: str

    def __init__(self, approximate: str = "tanh") -> None:
        super().__init__()
        if approximate != "tanh":
            raise ConfigurationError(
                f"Unsupported GELU approximation {approximate!r}; only 'tanh' is "
                "supported in Phase 04."
            )
        self.approximate = approximate

    def forward(self, x: Tensor) -> Tensor:
        return fn.gelu(x, approximate=self.approximate)

    def extra_repr(self) -> str:
        return f"approximate={self.approximate!r}"


class Softmax(Module):
    """Applies numerically stable Softmax along ``axis``."""

    axis: int

    def __init__(self, axis: int = -1) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        return fn.softmax(x, axis=self.axis)

    def extra_repr(self) -> str:
        return f"axis={self.axis}"


class LogSoftmax(Module):
    """Applies numerically stable LogSoftmax along ``axis``."""

    axis: int

    def __init__(self, axis: int = -1) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        return fn.log_softmax(x, axis=self.axis)

    def extra_repr(self) -> str:
        return f"axis={self.axis}"
