"""Finite-difference gradient verification utilities (float64)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from tensorix.autograd.mode import no_grad
from tensorix.core.tensor import Tensor
from tensorix.dtypes import FLOAT64
from tensorix.exceptions import NumericalError

__all__ = ["gradcheck"]


def gradcheck(
    func: Callable[..., Tensor],
    inputs: Sequence[Tensor],
    *,
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> bool:
    """Verify analytical gradients against central finite differences in float64.

    Parameters
    ----------
    func:
        Callable mapping ``*inputs`` to a scalar (or tensor) output. When the
        output is non-scalar, the check differentiates ``func(*inputs).sum()``.
    inputs:
        Sequence of floating-point tensors to differentiate with respect to.
    eps:
        Step size for central differences ``(f(x+eps) - f(x-eps)) / (2*eps)``.
    atol, rtol:
        Absolute and relative tolerances passed to ``numpy.allclose``.

    Raises
    ------
    NumericalError
        If any analytical gradient diverges from its finite-difference estimate.
    """
    fp64_inputs = [
        Tensor(inp.numpy(), dtype=FLOAT64, requires_grad=True) for inp in inputs
    ]

    output = func(*fp64_inputs)
    scalar = output if output.size == 1 else output.sum()
    scalar.backward()

    analytical_grads: list[np.ndarray[Any, Any]] = []
    for inp in fp64_inputs:
        if inp.grad is None:
            analytical_grads.append(np.zeros(inp.shape, dtype=np.float64))
        else:
            analytical_grads.append(inp.grad.numpy())

    # Central finite differences in float64 with no graph tracking.
    with no_grad():
        for idx, (inp, analytical) in enumerate(
            zip(fp64_inputs, analytical_grads, strict=True)
        ):
            numerical = np.zeros(inp.shape, dtype=np.float64)
            base_arr = inp.numpy()
            for flat_i in range(base_arr.size):
                plus = base_arr.copy()
                minus = base_arr.copy()
                plus.flat[flat_i] += eps
                minus.flat[flat_i] -= eps

                plus_args = list(fp64_inputs)
                minus_args = list(fp64_inputs)
                plus_args[idx] = Tensor(plus, dtype=FLOAT64)
                minus_args[idx] = Tensor(minus, dtype=FLOAT64)

                y_plus = func(*plus_args)
                y_minus = func(*minus_args)
                s_plus = float(
                    y_plus.item() if y_plus.size == 1 else y_plus.sum().item()
                )
                s_minus = float(
                    y_minus.item() if y_minus.size == 1 else y_minus.sum().item()
                )
                numerical.flat[flat_i] = (s_plus - s_minus) / (2.0 * eps)

            if not np.allclose(
                analytical,
                numerical,
                rtol=rtol,
                atol=atol,
                equal_nan=False,
            ):
                abs_diff = float(np.max(np.abs(analytical - numerical)))
                raise NumericalError(
                    f"gradcheck failed for input {idx} (shape {inp.shape}): "
                    f"max_abs_diff={abs_diff:.3e} (atol={atol}, rtol={rtol})."
                )

    return True
