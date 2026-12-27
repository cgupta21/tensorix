"""First-order optimization algorithms for TENSORIX."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from tensorix.autograd.mode import no_grad
from tensorix.exceptions import ConfigurationError
from tensorix.nn.parameter import Parameter
from tensorix.optim.base import Optimizer

__all__ = ["SGD", "Adagrad", "Adam", "AdamW", "RMSprop"]


def _check_non_negative(name: str, value: float) -> None:
    if value < 0.0:
        raise ConfigurationError(f"Invalid {name}={value}; must be >= 0.")


class SGD(Optimizer):
    """SGD with optional momentum, Nesterov momentum, and coupled weight decay."""

    def __init__(
        self,
        params: Iterable[Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-2,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        super().__init__(
            params,
            {
                "lr": float(lr),
                "momentum": float(momentum),
                "weight_decay": float(weight_decay),
                "nesterov": bool(nesterov),
            },
        )

    def validate_group(self, group: dict[str, Any]) -> None:
        _check_non_negative("lr", group["lr"])
        _check_non_negative("momentum", group["momentum"])
        _check_non_negative("weight_decay", group["weight_decay"])
        if group["nesterov"] and group["momentum"] <= 0.0:
            raise ConfigurationError("Nesterov momentum requires momentum > 0.")

    def step(self) -> None:
        with no_grad():
            for group in self.param_groups:
                lr: float = group["lr"]
                mu: float = group["momentum"]
                wd: float = group["weight_decay"]
                nesterov: bool = group["nesterov"]

                for param in group["params"]:
                    if param.grad is None:
                        continue
                    g = param.grad._data.astype(param.dtype, copy=True)
                    p_arr = param._data

                    if wd != 0.0:
                        g = g + wd * p_arr

                    if mu != 0.0:
                        state = self.state.setdefault(id(param), {})
                        if "momentum_buffer" not in state:
                            buf = g.copy()
                            state["momentum_buffer"] = buf
                        else:
                            buf = mu * state["momentum_buffer"] + g
                            state["momentum_buffer"] = buf
                        d_p = g + mu * buf if nesterov else buf
                    else:
                        d_p = g

                    param.set_data(p_arr - lr * d_p)


class Adam(Optimizer):
    """Adam optimizer with bias correction and coupled L2 weight decay."""

    def __init__(
        self,
        params: Iterable[Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(
            params,
            {
                "lr": float(lr),
                "betas": (float(betas[0]), float(betas[1])),
                "eps": float(eps),
                "weight_decay": float(weight_decay),
            },
        )

    def validate_group(self, group: dict[str, Any]) -> None:
        _check_non_negative("lr", group["lr"])
        _check_non_negative("eps", group["eps"])
        _check_non_negative("weight_decay", group["weight_decay"])
        b1, b2 = group["betas"]
        if not (0.0 <= b1 < 1.0):
            raise ConfigurationError(f"Invalid beta1={b1}; must be in [0, 1).")
        if not (0.0 <= b2 < 1.0):
            raise ConfigurationError(f"Invalid beta2={b2}; must be in [0, 1).")

    def step(self) -> None:
        with no_grad():
            for group in self.param_groups:
                lr: float = group["lr"]
                b1, b2 = group["betas"]
                eps: float = group["eps"]
                wd: float = group["weight_decay"]

                for param in group["params"]:
                    if param.grad is None:
                        continue
                    g = param.grad._data.astype(param.dtype, copy=True)
                    p_arr = param._data

                    if wd != 0.0:
                        g = g + wd * p_arr

                    state = self.state.setdefault(id(param), {})
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = np.zeros(param.shape, dtype=param.dtype)
                        state["exp_avg_sq"] = np.zeros(param.shape, dtype=param.dtype)

                    state["step"] += 1
                    t: int = state["step"]
                    exp_avg = b1 * state["exp_avg"] + (1.0 - b1) * g
                    exp_avg_sq = b2 * state["exp_avg_sq"] + (1.0 - b2) * (g * g)
                    state["exp_avg"] = exp_avg.astype(param.dtype, copy=False)
                    state["exp_avg_sq"] = exp_avg_sq.astype(param.dtype, copy=False)

                    bias_correction1 = 1.0 - b1**t
                    bias_correction2 = 1.0 - b2**t
                    m_hat = state["exp_avg"] / bias_correction1
                    v_hat = state["exp_avg_sq"] / bias_correction2
                    updated = p_arr - lr * m_hat / (np.sqrt(v_hat) + eps)
                    param.set_data(updated.astype(param.dtype, copy=False))


class AdamW(Adam):
    """AdamW optimizer with decoupled weight decay."""

    def __init__(
        self,
        params: Iterable[Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )

    def step(self) -> None:
        with no_grad():
            for group in self.param_groups:
                lr: float = group["lr"]
                b1, b2 = group["betas"]
                eps: float = group["eps"]
                wd: float = group["weight_decay"]

                for param in group["params"]:
                    if param.grad is None:
                        continue
                    g = param.grad._data.astype(param.dtype, copy=True)
                    p_arr = param._data

                    # Decoupled weight decay applied directly to parameter.
                    if wd != 0.0:
                        p_arr = p_arr * (1.0 - lr * wd)

                    state = self.state.setdefault(id(param), {})
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = np.zeros(param.shape, dtype=param.dtype)
                        state["exp_avg_sq"] = np.zeros(param.shape, dtype=param.dtype)

                    state["step"] += 1
                    t: int = state["step"]
                    exp_avg = b1 * state["exp_avg"] + (1.0 - b1) * g
                    exp_avg_sq = b2 * state["exp_avg_sq"] + (1.0 - b2) * (g * g)
                    state["exp_avg"] = exp_avg.astype(param.dtype, copy=False)
                    state["exp_avg_sq"] = exp_avg_sq.astype(param.dtype, copy=False)

                    bias_correction1 = 1.0 - b1**t
                    bias_correction2 = 1.0 - b2**t
                    m_hat = state["exp_avg"] / bias_correction1
                    v_hat = state["exp_avg_sq"] / bias_correction2
                    updated = p_arr - lr * m_hat / (np.sqrt(v_hat) + eps)
                    param.set_data(updated.astype(param.dtype, copy=False))


class RMSprop(Optimizer):
    """RMSprop optimizer with optional momentum and coupled L2 weight decay."""

    def __init__(
        self,
        params: Iterable[Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-2,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
    ) -> None:
        super().__init__(
            params,
            {
                "lr": float(lr),
                "alpha": float(alpha),
                "eps": float(eps),
                "weight_decay": float(weight_decay),
                "momentum": float(momentum),
            },
        )

    def validate_group(self, group: dict[str, Any]) -> None:
        _check_non_negative("lr", group["lr"])
        _check_non_negative("alpha", group["alpha"])
        _check_non_negative("eps", group["eps"])
        _check_non_negative("weight_decay", group["weight_decay"])
        _check_non_negative("momentum", group["momentum"])

    def step(self) -> None:
        with no_grad():
            for group in self.param_groups:
                lr: float = group["lr"]
                alpha: float = group["alpha"]
                eps: float = group["eps"]
                wd: float = group["weight_decay"]
                mu: float = group["momentum"]

                for param in group["params"]:
                    if param.grad is None:
                        continue
                    g = param.grad._data.astype(param.dtype, copy=True)
                    p_arr = param._data

                    if wd != 0.0:
                        g = g + wd * p_arr

                    state = self.state.setdefault(id(param), {})
                    if "square_avg" not in state:
                        state["square_avg"] = np.zeros(param.shape, dtype=param.dtype)
                    sq_avg = alpha * state["square_avg"] + (1.0 - alpha) * (g * g)
                    state["square_avg"] = sq_avg.astype(param.dtype, copy=False)

                    denom = np.sqrt(state["square_avg"]) + eps
                    if mu > 0.0:
                        if "momentum_buffer" not in state:
                            buf = np.zeros(param.shape, dtype=param.dtype)
                        else:
                            buf = state["momentum_buffer"]
                        buf = mu * buf + g / denom
                        state["momentum_buffer"] = buf.astype(param.dtype, copy=False)
                        updated = p_arr - lr * state["momentum_buffer"]
                    else:
                        updated = p_arr - lr * g / denom

                    param.set_data(updated.astype(param.dtype, copy=False))


class Adagrad(Optimizer):
    """Adagrad optimizer with accumulated squared gradients."""

    def __init__(
        self,
        params: Iterable[Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-2,
        eps: float = 1e-10,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(
            params,
            {
                "lr": float(lr),
                "eps": float(eps),
                "weight_decay": float(weight_decay),
            },
        )

    def validate_group(self, group: dict[str, Any]) -> None:
        _check_non_negative("lr", group["lr"])
        _check_non_negative("eps", group["eps"])
        _check_non_negative("weight_decay", group["weight_decay"])

    def step(self) -> None:
        with no_grad():
            for group in self.param_groups:
                lr: float = group["lr"]
                eps: float = group["eps"]
                wd: float = group["weight_decay"]

                for param in group["params"]:
                    if param.grad is None:
                        continue
                    g = param.grad._data.astype(param.dtype, copy=True)
                    p_arr = param._data

                    if wd != 0.0:
                        g = g + wd * p_arr

                    state = self.state.setdefault(id(param), {})
                    if "sum_sq" not in state:
                        state["sum_sq"] = np.zeros(param.shape, dtype=param.dtype)
                    sum_sq = state["sum_sq"] + g * g
                    state["sum_sq"] = sum_sq.astype(param.dtype, copy=False)

                    updated = p_arr - lr * g / (np.sqrt(state["sum_sq"]) + eps)
                    param.set_data(updated.astype(param.dtype, copy=False))
