"""Trainable Parameter abstraction for TENSORIX neural networks."""

from __future__ import annotations

from typing import Any

import numpy as np

from tensorix.autograd.mode import no_grad
from tensorix.core.tensor import Tensor, TensorInput
from tensorix.dtypes import DTypeLike
from tensorix.exceptions import AutogradError, DTypeError, ShapeError

__all__ = ["Parameter"]


class Parameter(Tensor):
    """A floating-point leaf ``Tensor`` marked as a trainable module parameter.

    Parameter identity (``id(param)``) remains stable across safe in-place
    value updates performed via :meth:`set_data`, which executes inside
    :func:`tensorix.no_grad` and preserves defensive copy isolation.
    """

    def __init__(
        self,
        data: TensorInput,
        *,
        dtype: DTypeLike | None = None,
        device: str | None = None,
        requires_grad: bool = True,
    ) -> None:
        super().__init__(
            data,
            dtype=dtype,
            device=device,
            copy=True,
            requires_grad=requires_grad,
        )
        if not np.issubdtype(self.dtype, np.floating):
            raise DTypeError(
                f"Parameter must have a floating-point dtype, got {self.dtype.name!r}."
            )

    def set_data(self, new_data: Tensor | np.ndarray[Any, Any]) -> Parameter:
        """Safely replace underlying storage while preserving parameter identity.

        Runs inside :func:`tensorix.no_grad`, validates shape and dtype, and
        writes a fresh defensive copy into ``_data`` without attaching any
        computational graph history.
        """
        if not self.is_leaf:
            raise AutogradError("Cannot call set_data() on a non-leaf parameter.")
        arr = new_data._data if isinstance(new_data, Tensor) else new_data
        if not isinstance(arr, np.ndarray):
            raise DTypeError(
                f"set_data expects a Tensor or NumPy ndarray, "
                f"got {type(new_data).__name__}."
            )
        if arr.shape != self.shape:
            raise ShapeError(
                f"Cannot update Parameter of shape {self.shape} with shape {arr.shape}."
            )
        if arr.dtype != self.dtype:
            raise DTypeError(
                f"Cannot update Parameter of dtype {self.dtype.name!r} "
                f"with dtype {arr.dtype.name!r}."
            )
        with no_grad():
            self._data = arr.copy()
        return self

    def __repr__(self) -> str:
        body = np.array2string(
            self._data,
            separator=", ",
            prefix="Parameter(",
        )
        return (
            f"Parameter({body}, dtype={self._data.dtype.name}, "
            f"requires_grad={self._requires_grad})"
        )
