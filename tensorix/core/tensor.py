"""NumPy-backed CPU Tensor implementation for TENSORIX."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from tensorix.config import SUPPORTED_DEVICES, get_config
from tensorix.dtypes import (
    BOOL,
    FLOAT32,
    FLOAT64,
    INT32,
    INT64,
    DTypeLike,
    resolve_dtype,
)
from tensorix.exceptions import AutogradError, DeviceError, DTypeError, ShapeError

if TYPE_CHECKING:
    from tensorix.autograd.node import Node

__all__ = ["Tensor", "TensorInput"]

type TensorInput = Tensor | np.ndarray[Any, Any] | Sequence[Any] | bool | int | float


def _validate_device(device: str | None) -> str:
    resolved = get_config().default_device if device is None else device
    if resolved not in SUPPORTED_DEVICES:
        raise DeviceError(
            f"Unsupported device {resolved!r}. "
            f"TENSORIX v1.0.0 supports only: {', '.join(SUPPORTED_DEVICES)}."
        )
    return resolved


def _infer_array_and_dtype(
    data: TensorInput,
    dtype: DTypeLike | None,
    *,
    copy: bool,
) -> np.ndarray[Any, Any]:
    """Convert raw input into a validated NumPy array with canonical dtype."""
    cfg = get_config()
    target_dtype: np.dtype[np.generic] | None = (
        resolve_dtype(dtype) if dtype is not None else None
    )

    if isinstance(data, Tensor):
        base = data._data
        if target_dtype is not None and target_dtype != base.dtype:
            return base.astype(target_dtype, copy=True)
        return base.copy() if copy else base

    if isinstance(data, np.ndarray):
        if target_dtype is not None:
            return data.astype(target_dtype, copy=copy)
        # Validate existing ndarray dtype (rejects float16, complex, uint8, etc.)
        resolved = resolve_dtype(data.dtype)
        return data.astype(resolved, copy=copy)

    if isinstance(data, bool):
        resolved = target_dtype if target_dtype is not None else cfg.default_bool_dtype
        return np.asarray(data, dtype=resolved)

    if isinstance(data, int):
        resolved = target_dtype if target_dtype is not None else cfg.default_int_dtype
        return np.asarray(data, dtype=resolved)

    if isinstance(data, float):
        resolved = target_dtype if target_dtype is not None else cfg.default_float_dtype
        return np.asarray(data, dtype=resolved)

    # Sequence or nested Python container
    try:
        arr = np.asarray(data)
    except ValueError as exc:
        raise ShapeError(
            f"Cannot construct a Tensor from ragged or inhomogeneous data: {exc}"
        ) from exc
    if arr.dtype == object:
        raise DTypeError("Cannot construct a Tensor from ragged or object-typed data.")

    if target_dtype is not None:
        return arr.astype(target_dtype, copy=True)

    # Map NumPy's Python-inferred default dtypes to TENSORIX config defaults.
    if arr.size == 0 and arr.dtype == np.float64:
        return arr.astype(cfg.default_float_dtype, copy=False)
    if arr.dtype == np.bool_:
        return arr.astype(cfg.default_bool_dtype, copy=False)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(cfg.default_int_dtype, copy=False)
    if np.issubdtype(arr.dtype, np.floating):
        return arr.astype(cfg.default_float_dtype, copy=False)

    resolved = resolve_dtype(arr.dtype)
    return arr.astype(resolved, copy=True)


class Tensor:
    """N-dimensional CPU array backed by a NumPy ``ndarray``.

    Storage & Aliasing Semantics
    ----------------------------
    - By default (``copy=True``), constructing a ``Tensor`` copies the source
      data so subsequent mutations to external arrays never corrupt internal
      storage.
    - Explicit zero-copy ``.numpy(copy=False)`` and ``__array__(copy=False)``
      return **read-only** views (``flags.writeable == False``). Note that a
      NumPy read-only view only blocks writes through that view object; autograd
      graph nodes therefore store independent defensive copies of all saved
      arrays so backward computation remains mutation-safe.
    - :meth:`clone` always returns an independent deep copy.
    - View-returning shape operations (such as ``reshape``, ``squeeze``,
      ``unsqueeze``, ``transpose``, ``permute``, and basic slicing) return
      new ``Tensor`` instances that copy when needed so internal storage is
      never accidentally aliased across mutable handles.
    """

    __array_priority__: Final[int] = 1000
    __slots__ = ("_data", "_device", "_grad", "_grad_fn", "_requires_grad")

    _data: np.ndarray[Any, Any]
    _device: str
    _requires_grad: bool
    _grad: Tensor | None
    _grad_fn: Node | None

    def __init__(
        self,
        data: TensorInput,
        *,
        dtype: DTypeLike | None = None,
        device: str | None = None,
        copy: bool = True,
        requires_grad: bool = False,
    ) -> None:
        self._device = _validate_device(device)
        arr = _infer_array_and_dtype(data, dtype, copy=copy)
        # Ensure we store a canonical supported dtype.
        if arr.dtype not in (FLOAT32, FLOAT64, INT32, INT64, BOOL):
            arr = arr.astype(resolve_dtype(arr.dtype), copy=False)
        if requires_grad and not np.issubdtype(arr.dtype, np.floating):
            raise DTypeError(
                f"Only floating-point tensors may require gradients, "
                f"got {arr.dtype.name!r}."
            )
        self._data = arr
        self._requires_grad = bool(requires_grad)
        self._grad = None
        self._grad_fn = None

    @classmethod
    def _from_validated_ndarray(
        cls,
        data: np.ndarray[Any, Any],
        *,
        device: str = "cpu",
        requires_grad: bool = False,
        grad_fn: Node | None = None,
    ) -> Tensor:
        """Internal fast-path constructor for validated framework ops."""
        instance = cls.__new__(cls)
        instance._data = data
        instance._device = device
        instance._requires_grad = requires_grad
        instance._grad = None
        instance._grad_fn = grad_fn
        return instance

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def shape(self) -> tuple[int, ...]:
        """Dimensions of the tensor."""
        return tuple(int(dim) for dim in self._data.shape)

    @property
    def ndim(self) -> int:
        """Number of dimensions (rank) of the tensor."""
        return int(self._data.ndim)

    @property
    def size(self) -> int:
        """Total number of elements in the tensor."""
        return int(self._data.size)

    @property
    def dtype(self) -> np.dtype[np.generic]:
        """Canonical NumPy dtype of the tensor elements."""
        dt: np.dtype[np.generic] = self._data.dtype
        return dt

    @property
    def strides(self) -> tuple[int, ...]:
        """Byte strides along each dimension."""
        return tuple(int(s) for s in self._data.strides)

    @property
    def device(self) -> str:
        """Execution device (always ``"cpu"`` in v1.0.0)."""
        return self._device

    # ------------------------------------------------------------------
    # Autograd Properties & Lifecycle Controls
    # ------------------------------------------------------------------
    @property
    def requires_grad(self) -> bool:
        """Whether operations involving this tensor track gradients."""
        return self._requires_grad

    @property
    def grad(self) -> Tensor | None:
        """Accumulated gradient for leaf tensors, or ``None``."""
        return self._grad

    @property
    def grad_fn(self) -> Node | None:
        """Computational graph node that produced this tensor, or ``None``."""
        return self._grad_fn

    @property
    def is_leaf(self) -> bool:
        """Return ``True`` if this tensor has no ``grad_fn``."""
        return self._grad_fn is None

    def requires_grad_(self, mode: bool = True) -> Tensor:
        """Enable or disable gradient tracking in-place on a leaf tensor."""
        if not self.is_leaf:
            raise AutogradError("requires_grad_() can only be changed on leaf tensors.")
        if mode and not np.issubdtype(self._data.dtype, np.floating):
            raise DTypeError(
                f"Only floating-point tensors may require gradients, "
                f"got {self._data.dtype.name!r}."
            )
        self._requires_grad = bool(mode)
        if not self._requires_grad:
            self._grad = None
        return self

    def detach(self) -> Tensor:
        """Return a new leaf tensor sharing no mutable storage or graph history."""
        return Tensor._from_validated_ndarray(
            self._data.copy(),
            device=self._device,
            requires_grad=False,
            grad_fn=None,
        )

    def zero_grad(self) -> None:
        """Clear accumulated gradient buffer."""
        self._grad = None

    def backward(
        self,
        gradient: Tensor | None = None,
        retain_graph: bool = False,
    ) -> None:
        """Compute reverse-mode gradients with respect to reachable leaf tensors."""
        from tensorix.autograd.engine import run_backward

        run_backward(self, gradient=gradient, retain_graph=retain_graph)

    # ------------------------------------------------------------------
    # Interoperability & Conversion
    # ------------------------------------------------------------------
    def numpy(self, *, copy: bool = True) -> np.ndarray[Any, Any]:
        """Convert this tensor to a NumPy ``ndarray``.

        Parameters
        ----------
        copy:
            If ``True`` (default), returns an independent writeable copy so
            mutations cannot affect internal storage. If ``False``, returns a
            zero-copy **read-only** view (``flags.writeable == False``).
        """
        if copy:
            return self._data.copy()
        view = self._data.view()
        view.flags.writeable = False
        return view

    def __array__(
        self,
        dtype: Any | None = None,
        copy: bool | None = None,
    ) -> np.ndarray[Any, Any]:
        """NumPy array protocol with safe non-mutating semantics.

        Returns a defensive copy when ``copy`` is ``None`` or ``True``. When
        ``copy=False`` is explicitly requested and no dtype cast is required,
        returns a read-only zero-copy view.
        """
        target = np.dtype(dtype) if dtype is not None else None
        if copy is False:
            if target is not None and target != self._data.dtype:
                raise ValueError(
                    "Cannot return a zero-copy NumPy view while casting dtype "
                    f"from {self._data.dtype} to {target}."
                )
            view = self._data.view()
            view.flags.writeable = False
            return view
        if target is not None:
            return self._data.astype(target, copy=True)
        return self._data.copy()

    def tolist(self) -> Any:
        """Return the tensor contents as nested Python lists (or a scalar)."""
        return self._data.tolist()

    def item(self) -> bool | int | float:
        """Return the single element as a Python scalar.

        Raises
        ------
        ShapeError
            If the tensor does not contain exactly one element.
        """
        if self._data.size != 1:
            raise ShapeError(
                f"item() is only valid for single-element tensors, "
                f"got shape {self.shape} with {self.size} elements."
            )
        value: bool | int | float = self._data.item()
        return value

    def clone(self) -> Tensor:
        """Return a deep copy sharing no storage with this tensor."""
        return Tensor._from_validated_ndarray(self._data.copy(), device=self._device)

    def astype(self, dtype: DTypeLike, *, copy: bool = True) -> Tensor:
        """Return a tensor converted to the specified supported dtype."""
        from tensorix.autograd.functions import astype_backward
        from tensorix.autograd.mode import is_grad_enabled
        from tensorix.autograd.node import Node

        target = resolve_dtype(dtype)
        if not copy and target == self._data.dtype:
            return self
        data = self._data.astype(target, copy=True)
        if (
            is_grad_enabled()
            and self._requires_grad
            and np.issubdtype(self._data.dtype, np.floating)
            and np.issubdtype(target, np.floating)
        ):
            node = Node("astype", (self,), (self._data.dtype,), astype_backward)
            out = Tensor._from_validated_ndarray(
                data,
                device=self._device,
                requires_grad=True,
                grad_fn=node,
            )
            node.output_id = id(out)
            return out
        return Tensor._from_validated_ndarray(data, device=self._device)

    # ------------------------------------------------------------------
    # Indexing & Container Protocol
    # ------------------------------------------------------------------
    def _normalize_index(self, index: Any) -> Any:
        if isinstance(index, Tensor):
            return index._data.copy()
        if isinstance(index, np.ndarray):
            return index.copy()
        if isinstance(index, tuple):
            return tuple(
                item._data.copy()
                if isinstance(item, Tensor)
                else (item.copy() if isinstance(item, np.ndarray) else item)
                for item in index
            )
        return index

    def __getitem__(self, index: Any) -> Tensor:
        from tensorix.autograd.functions import getitem_backward
        from tensorix.autograd.mode import is_grad_enabled
        from tensorix.autograd.node import Node

        normalized = self._normalize_index(index)
        try:
            result = self._data[normalized]
        except IndexError as exc:
            raise ShapeError(f"Invalid index for shape {self.shape}: {exc}") from exc
        # Indexing a single element returns a NumPy scalar; wrap as 0-D Tensor.
        arr = np.asarray(result, dtype=self._data.dtype)
        if arr.base is not None:
            arr = arr.copy()
        if (
            is_grad_enabled()
            and self._requires_grad
            and np.issubdtype(self._data.dtype, np.floating)
        ):
            node = Node(
                "getitem",
                (self,),
                (self.shape, normalized, self._data.dtype),
                getitem_backward,
            )
            out = Tensor._from_validated_ndarray(
                arr,
                device=self._device,
                requires_grad=True,
                grad_fn=node,
            )
            node.output_id = id(out)
            return out
        return Tensor._from_validated_ndarray(arr, device=self._device)

    def __len__(self) -> int:
        if self._data.ndim == 0:
            raise ShapeError("len() of a 0-dimensional tensor is undefined.")
        return int(self._data.shape[0])

    def __iter__(self) -> Iterator[Tensor]:
        if self._data.ndim == 0:
            raise ShapeError("Cannot iterate over a 0-dimensional tensor.")
        for i in range(self._data.shape[0]):
            yield self[i]

    def __bool__(self) -> bool:
        if self._data.size != 1:
            raise ShapeError(
                f"The truth value of a Tensor with {self.size} elements is ambiguous."
            )
        return bool(self._data.item())

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        body = np.array2string(
            self._data,
            separator=", ",
            prefix="Tensor(",
        )
        return f"Tensor({body}, dtype={self._data.dtype.name})"

    def __str__(self) -> str:
        return self.__repr__()

    # ------------------------------------------------------------------
    # Arithmetic & Comparison Operators (delegate to tensorix.core.ops)
    # ------------------------------------------------------------------
    def __add__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.add(self, other)

    def __radd__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.add(other, self)

    def __sub__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.sub(self, other)

    def __rsub__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.sub(other, self)

    def __mul__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.mul(self, other)

    def __rmul__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.mul(other, self)

    def __truediv__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.true_div(self, other)

    def __rtruediv__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.true_div(other, self)

    def __floordiv__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.floor_div(self, other)

    def __rfloordiv__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.floor_div(other, self)

    def __mod__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.mod(self, other)

    def __rmod__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.mod(other, self)

    def __pow__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.pow(self, other)

    def __rpow__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.pow(other, self)

    def __matmul__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.matmul(self, other)

    def __rmatmul__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.matmul(other, self)

    def __neg__(self) -> Tensor:
        from tensorix.core import ops

        return ops.neg(self)

    def __pos__(self) -> Tensor:
        from tensorix.core import ops

        return ops.pos(self)

    def __abs__(self) -> Tensor:
        from tensorix.core import ops

        return ops.abs(self)

    def __eq__(self, other: object) -> Tensor:  # type: ignore[override]
        from tensorix.core import ops

        return ops.eq(self, other)  # type: ignore[arg-type]

    def __ne__(self, other: object) -> Tensor:  # type: ignore[override]
        from tensorix.core import ops

        return ops.ne(self, other)  # type: ignore[arg-type]

    def __lt__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.lt(self, other)

    def __le__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.le(self, other)

    def __gt__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.gt(self, other)

    def __ge__(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.ge(self, other)

    # ------------------------------------------------------------------
    # Fluent Math, Reduction & Shape Methods
    # ------------------------------------------------------------------
    def dot(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.dot(self, other)

    def matmul(self, other: TensorInput) -> Tensor:
        from tensorix.core import ops

        return ops.matmul(self, other)

    def exp(self) -> Tensor:
        from tensorix.core import ops

        return ops.exp(self)

    def log(self) -> Tensor:
        from tensorix.core import ops

        return ops.log(self)

    def sqrt(self) -> Tensor:
        from tensorix.core import ops

        return ops.sqrt(self)

    def sin(self) -> Tensor:
        from tensorix.core import ops

        return ops.sin(self)

    def cos(self) -> Tensor:
        from tensorix.core import ops

        return ops.cos(self)

    def tanh(self) -> Tensor:
        from tensorix.core import ops

        return ops.tanh(self)

    def sum(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
    ) -> Tensor:
        from tensorix.core import ops

        return ops.sum(self, axis=axis, keepdims=keepdims)

    def mean(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
    ) -> Tensor:
        from tensorix.core import ops

        return ops.mean(self, axis=axis, keepdims=keepdims)

    def min(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
    ) -> Tensor:
        from tensorix.core import ops

        return ops.min(self, axis=axis, keepdims=keepdims)

    def max(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
    ) -> Tensor:
        from tensorix.core import ops

        return ops.max(self, axis=axis, keepdims=keepdims)

    def var(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        ddof: int = 0,
    ) -> Tensor:
        from tensorix.core import ops

        return ops.var(self, axis=axis, keepdims=keepdims, ddof=ddof)

    def std(
        self,
        axis: int | tuple[int, ...] | None = None,
        *,
        keepdims: bool = False,
        ddof: int = 0,
    ) -> Tensor:
        from tensorix.core import ops

        return ops.std(self, axis=axis, keepdims=keepdims, ddof=ddof)

    def argmin(
        self,
        axis: int | None = None,
        *,
        keepdims: bool = False,
    ) -> Tensor:
        from tensorix.core import ops

        return ops.argmin(self, axis=axis, keepdims=keepdims)

    def argmax(
        self,
        axis: int | None = None,
        *,
        keepdims: bool = False,
    ) -> Tensor:
        from tensorix.core import ops

        return ops.argmax(self, axis=axis, keepdims=keepdims)

    def reshape(self, *shape: int | tuple[int, ...]) -> Tensor:
        from tensorix.core import ops

        if len(shape) == 1 and isinstance(shape[0], tuple):
            target = shape[0]
        else:
            target = tuple(int(dim) for dim in shape)  # type: ignore[arg-type]
        return ops.reshape(self, target)

    def flatten(self) -> Tensor:
        from tensorix.core import ops

        return ops.flatten(self)

    def squeeze(self, axis: int | tuple[int, ...] | None = None) -> Tensor:
        from tensorix.core import ops

        return ops.squeeze(self, axis=axis)

    def unsqueeze(self, axis: int) -> Tensor:
        from tensorix.core import ops

        return ops.unsqueeze(self, axis=axis)

    def transpose(self, *axes: int | tuple[int, ...]) -> Tensor:
        from tensorix.core import ops

        if not axes:
            return ops.transpose(self, None)
        if len(axes) == 1 and isinstance(axes[0], tuple):
            return ops.transpose(self, axes[0])
        return ops.transpose(self, tuple(int(a) for a in axes))  # type: ignore[arg-type]

    @property
    def T(self) -> Tensor:  # noqa: N802
        """Matrix/tensor transpose with reversed axis order."""
        from tensorix.core import ops

        return ops.transpose(self, None)

    def permute(self, *axes: int | tuple[int, ...]) -> Tensor:
        from tensorix.core import ops

        if len(axes) == 1 and isinstance(axes[0], tuple):
            target = axes[0]
        else:
            target = tuple(int(a) for a in axes)  # type: ignore[arg-type]
        return ops.permute(self, target)
