"""Normalization layers (BatchNorm1d, BatchNorm2d, LayerNorm) with autograd."""

from __future__ import annotations

from typing import Any

import numpy as np

from tensorix.autograd.mode import is_grad_enabled, no_grad
from tensorix.autograd.node import Node
from tensorix.config import get_config
from tensorix.core.tensor import Tensor
from tensorix.dtypes import DTypeLike, resolve_dtype
from tensorix.exceptions import ConfigurationError, DTypeError, ShapeError
from tensorix.nn.module import Module
from tensorix.nn.parameter import Parameter

__all__ = ["BatchNorm1d", "BatchNorm2d", "LayerNorm"]

type NDArray = np.ndarray[Any, Any]


def _batch_norm_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    x_hat, inv_std, weight, axes, is_training, affine, x_req, w_req, b_req = saved
    m = 1
    for ax in axes:
        m *= x_hat.shape[ax]

    dw = np.sum(grad_out * x_hat, axis=axes) if (affine and w_req) else None
    db = np.sum(grad_out, axis=axes) if (affine and b_req) else None

    if not x_req:
        return (None, dw, db) if affine else (None,)

    if affine and weight is not None:
        w_shape = [1] * x_hat.ndim
        w_shape[1] = weight.shape[0]
        dy = grad_out * weight.reshape(tuple(w_shape))
    else:
        dy = grad_out

    if not is_training:
        dx = dy * inv_std
    else:
        dy_sum = np.sum(dy, axis=axes, keepdims=True)
        dy_xhat_sum = np.sum(dy * x_hat, axis=axes, keepdims=True)
        dx = (inv_std / float(m)) * (float(m) * dy - dy_sum - x_hat * dy_xhat_sum)

    return (dx, dw, db) if affine else (dx,)


class _BatchNormBase(Module):
    num_features: int
    eps: float
    momentum: float
    affine: bool
    weight: Parameter | None
    bias: Parameter | None
    running_mean: Tensor
    running_var: Tensor

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        *,
        dtype: DTypeLike | None = None,
    ) -> None:
        super().__init__()
        if num_features <= 0:
            raise ConfigurationError(
                f"num_features must be positive, got {num_features}."
            )
        if eps <= 0.0:
            raise ConfigurationError(f"eps must be > 0, got {eps}.")
        if not (0.0 <= momentum <= 1.0):
            raise ConfigurationError(f"momentum must be in [0, 1], got {momentum}.")
        self.num_features = num_features
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.affine = bool(affine)
        resolved = (
            resolve_dtype(dtype)
            if dtype is not None
            else get_config().default_float_dtype
        )
        if self.affine:
            self.weight = Parameter(np.ones((num_features,), dtype=resolved))
            self.bias = Parameter(np.zeros((num_features,), dtype=resolved))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
        self.register_buffer(
            "running_mean", Tensor(np.zeros((num_features,), dtype=resolved))
        )
        self.register_buffer(
            "running_var", Tensor(np.ones((num_features,), dtype=resolved))
        )

    def _check_input(self, x: Tensor) -> tuple[int, ...]:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        if not np.issubdtype(x.dtype, np.floating):
            raise DTypeError(
                f"{type(self).__name__} requires floating-point input, "
                f"got {x.dtype.name!r}."
            )
        axes = self._check_input(x)
        param_shape = [1] * x.ndim
        param_shape[1] = self.num_features
        p_shape = tuple(param_shape)

        if self.training:
            count = 1
            for ax in axes:
                count *= x.shape[ax]
            if count < 2:
                raise ShapeError(
                    f"{type(self).__name__} requires at least 2 elements per channel "
                    f"during training, got {count} for shape {x.shape}."
                )
            mean = np.mean(x._data, axis=axes, keepdims=True)
            var = np.var(x._data, axis=axes, keepdims=True, ddof=0)
            var_unbiased = np.var(x._data, axis=axes, keepdims=True, ddof=1)
            with no_grad():
                m = self.momentum
                self.running_mean._data = (
                    (1.0 - m) * self.running_mean._data + m * mean.reshape(-1)
                ).astype(self.running_mean.dtype, copy=False)
                self.running_var._data = (
                    (1.0 - m) * self.running_var._data + m * var_unbiased.reshape(-1)
                ).astype(self.running_var.dtype, copy=False)
        else:
            mean = self.running_mean._data.reshape(p_shape)
            var = self.running_var._data.reshape(p_shape)

        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x._data - mean) * inv_std
        if self.affine and self.weight is not None and self.bias is not None:
            out_arr = x_hat * self.weight._data.reshape(
                p_shape
            ) + self.bias._data.reshape(p_shape)
            inputs: tuple[Tensor, ...] = (x, self.weight, self.bias)
            w_arr: NDArray | None = self.weight._data
            w_req = self.weight.requires_grad
            b_req = self.bias.requires_grad
        else:
            out_arr = x_hat
            inputs = (x,)
            w_arr = None
            w_req = False
            b_req = False

        out_arr = np.asarray(out_arr, dtype=x.dtype)
        if is_grad_enabled() and any(t.requires_grad for t in inputs):
            saved = (
                x_hat,
                inv_std,
                w_arr,
                axes,
                self.training,
                self.affine,
                x.requires_grad,
                w_req,
                b_req,
            )
            node = Node(type(self).__name__, inputs, saved, _batch_norm_backward)
            out = Tensor._from_validated_ndarray(
                out_arr, device=x.device, requires_grad=True, grad_fn=node
            )
            node.output_id = id(out)
            return out
        return Tensor._from_validated_ndarray(out_arr, device=x.device)

    def extra_repr(self) -> str:
        return (
            f"{self.num_features}, eps={self.eps}, momentum={self.momentum}, "
            f"affine={self.affine}"
        )


class BatchNorm1d(_BatchNormBase):
    """Batch normalization over 2-D ``(N, C)`` inputs."""

    def _check_input(self, x: Tensor) -> tuple[int, ...]:
        if x.ndim != 2:
            raise ShapeError(f"BatchNorm1d expects 2-D (N, C) input, got {x.shape}.")
        if x.shape[1] != self.num_features:
            raise ShapeError(
                f"BatchNorm1d expected {self.num_features} features, got {x.shape[1]}."
            )
        return (0,)


class BatchNorm2d(_BatchNormBase):
    """Batch normalization over 4-D NCHW ``(N, C, H, W)`` inputs."""

    def _check_input(self, x: Tensor) -> tuple[int, ...]:
        if x.ndim != 4:
            raise ShapeError(f"BatchNorm2d expects 4-D NCHW input, got {x.shape}.")
        if x.shape[1] != self.num_features:
            raise ShapeError(
                f"BatchNorm2d expected {self.num_features} channels, got {x.shape[1]}."
            )
        return (0, 2, 3)


def _layer_norm_backward(
    grad_out: NDArray, saved: tuple[Any, ...]
) -> tuple[NDArray | None, ...]:
    x_hat, inv_std, weight, norm_axes, outer_axes, affine, x_req, w_req, b_req = saved
    n_norm = 1
    for ax in norm_axes:
        n_norm *= x_hat.shape[ax]

    dw = np.sum(grad_out * x_hat, axis=outer_axes) if (affine and w_req) else None
    db = np.sum(grad_out, axis=outer_axes) if (affine and b_req) else None

    if not x_req:
        return (None, dw, db) if affine else (None,)

    dy = grad_out * weight if (affine and weight is not None) else grad_out
    dy_sum = np.sum(dy, axis=norm_axes, keepdims=True)
    dy_xhat_sum = np.sum(dy * x_hat, axis=norm_axes, keepdims=True)
    dx = (inv_std / float(n_norm)) * (float(n_norm) * dy - dy_sum - x_hat * dy_xhat_sum)
    return (dx, dw, db) if affine else (dx,)


class LayerNorm(Module):
    """Layer normalization across trailing ``normalized_shape`` dimensions."""

    normalized_shape: tuple[int, ...]
    eps: float
    affine: bool
    weight: Parameter | None
    bias: Parameter | None

    def __init__(
        self,
        normalized_shape: int | tuple[int, ...],
        eps: float = 1e-5,
        affine: bool = True,
        *,
        dtype: DTypeLike | None = None,
    ) -> None:
        super().__init__()
        shape = (
            (normalized_shape,)
            if isinstance(normalized_shape, int)
            else tuple(normalized_shape)
        )
        if not shape or any(d <= 0 for d in shape):
            raise ConfigurationError(
                f"normalized_shape must contain positive dims, got {shape}."
            )
        if eps <= 0.0:
            raise ConfigurationError(f"eps must be > 0, got {eps}.")
        self.normalized_shape = shape
        self.eps = float(eps)
        self.affine = bool(affine)
        resolved = (
            resolve_dtype(dtype)
            if dtype is not None
            else get_config().default_float_dtype
        )
        if self.affine:
            self.weight = Parameter(np.ones(shape, dtype=resolved))
            self.bias = Parameter(np.zeros(shape, dtype=resolved))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: Tensor) -> Tensor:
        if not np.issubdtype(x.dtype, np.floating):
            raise DTypeError(
                f"LayerNorm requires floating-point input, got {x.dtype.name!r}."
            )
        k = len(self.normalized_shape)
        if x.ndim < k or x.shape[-k:] != self.normalized_shape:
            raise ShapeError(
                f"LayerNorm expected trailing shape {self.normalized_shape}, "
                f"got {x.shape}."
            )
        norm_axes = tuple(range(x.ndim - k, x.ndim))
        outer_axes = tuple(range(x.ndim - k))
        mean = np.mean(x._data, axis=norm_axes, keepdims=True)
        var = np.var(x._data, axis=norm_axes, keepdims=True, ddof=0)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x._data - mean) * inv_std

        if self.affine and self.weight is not None and self.bias is not None:
            out_arr = x_hat * self.weight._data + self.bias._data
            inputs: tuple[Tensor, ...] = (x, self.weight, self.bias)
            w_arr: NDArray | None = self.weight._data
            w_req = self.weight.requires_grad
            b_req = self.bias.requires_grad
        else:
            out_arr = x_hat
            inputs = (x,)
            w_arr = None
            w_req = False
            b_req = False

        out_arr = np.asarray(out_arr, dtype=x.dtype)
        if is_grad_enabled() and any(t.requires_grad for t in inputs):
            saved = (
                x_hat,
                inv_std,
                w_arr,
                norm_axes,
                outer_axes,
                self.affine,
                x.requires_grad,
                w_req,
                b_req,
            )
            node = Node("LayerNorm", inputs, saved, _layer_norm_backward)
            out = Tensor._from_validated_ndarray(
                out_arr, device=x.device, requires_grad=True, grad_fn=node
            )
            node.output_id = id(out)
            return out
        return Tensor._from_validated_ndarray(out_arr, device=x.device)

    def extra_repr(self) -> str:
        return f"{self.normalized_shape}, eps={self.eps}, affine={self.affine}"
