"""Base Module abstraction with registration, traversal, and state management."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from tensorix.core.tensor import Tensor
from tensorix.exceptions import ConfigurationError, DTypeError, ShapeError
from tensorix.nn.parameter import Parameter

__all__ = ["Module"]


def _contains_module(root: Module, target: Module, visited: set[int]) -> bool:
    """Return ``True`` if ``target`` is reachable in ``root``'s submodule graph."""
    root_id = id(root)
    if root_id == id(target):
        return True
    if root_id in visited:
        return False
    visited.add(root_id)
    for child in root._modules.values():
        if _contains_module(child, target, visited):
            return True
    return False


class Module:
    """Base class for all TENSORIX neural network layers and containers."""

    _parameters: dict[str, Parameter | None]
    _buffers: dict[str, Tensor | None]
    _modules: dict[str, Module]
    training: bool

    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "training", True)

    def __setattr__(self, name: str, value: Any) -> None:
        params = self.__dict__.get("_parameters")
        modules = self.__dict__.get("_modules")

        if isinstance(value, Parameter):
            if params is None:
                raise ConfigurationError(
                    "Cannot assign Parameter before calling Module.__init__()."
                )
            if modules is not None:
                modules.pop(name, None)
            params[name] = value
            object.__setattr__(self, name, value)
            return

        if isinstance(value, Module):
            if modules is None:
                raise ConfigurationError(
                    "Cannot assign Module before calling Module.__init__()."
                )
            if _contains_module(value, self, set()):
                raise ConfigurationError(
                    f"Cyclic module registration detected when assigning {name!r}."
                )
            if params is not None:
                params.pop(name, None)
            modules[name] = value
            object.__setattr__(self, name, value)
            return

        # Reassigning an existing param/module attribute removes old registration.
        if params is not None and name in params:
            params.pop(name, None)
        if modules is not None and name in modules:
            modules.pop(name, None)
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        params = self.__dict__.get("_parameters")
        modules = self.__dict__.get("_modules")
        if params is not None:
            params.pop(name, None)
        if modules is not None:
            modules.pop(name, None)
        object.__delattr__(self, name)

    def register_parameter(self, name: str, param: Parameter | None) -> None:
        """Explicitly register a parameter (or ``None`` placeholder) by name."""
        if not name or "." in name:
            raise ConfigurationError(
                f"Parameter name must be non-empty and contain no '.', got {name!r}."
            )
        if param is not None and not isinstance(param, Parameter):
            raise DTypeError(
                f"Expected Parameter or None for {name!r}, got {type(param).__name__}."
            )
        self._modules.pop(name, None)
        self._parameters[name] = param
        object.__setattr__(self, name, param)

    def add_module(self, name: str, module: Module) -> None:
        """Explicitly register a child module by name."""
        if not name or "." in name:
            raise ConfigurationError(
                f"Module name must be non-empty and contain no '.', got {name!r}."
            )
        if not isinstance(module, Module):
            raise ConfigurationError(
                f"Expected Module for {name!r}, got {type(module).__name__}."
            )
        if _contains_module(module, self, set()):
            raise ConfigurationError(
                f"Cyclic module registration detected when adding {name!r}."
            )
        self._parameters.pop(name, None)
        self._modules[name] = module
        object.__setattr__(self, name, module)

    def register_buffer(self, name: str, tensor: Tensor | None) -> None:
        """Register a non-trainable persistent buffer included in ``state_dict``."""
        if not name or "." in name:
            raise ConfigurationError(
                f"Buffer name must be non-empty and contain no '.', got {name!r}."
            )
        if tensor is not None and not isinstance(tensor, Tensor):
            raise DTypeError(
                f"Expected Tensor or None for buffer {name!r}, "
                f"got {type(tensor).__name__}."
            )
        if tensor is not None and isinstance(tensor, Parameter):
            raise ConfigurationError(
                f"Buffer {name!r} cannot be a Parameter; assign it directly instead."
            )
        stored = tensor.detach() if tensor is not None else None
        self._buffers[name] = stored
        object.__setattr__(self, name, stored)

    def named_buffers(
        self,
        *,
        prefix: str = "",
        recurse: bool = True,
    ) -> Iterator[tuple[str, Tensor]]:
        """Yield unique ``(name, buffer)`` pairs (shared buffers yielded once)."""
        memo: set[int] = set()
        modules_iter: Iterator[tuple[str, Module]]
        if recurse:
            modules_iter = self.named_modules(prefix=prefix)
        else:
            modules_iter = iter([(prefix, self)])
        for mod_prefix, mod in modules_iter:
            for name, buf in mod._buffers.items():
                if buf is None or id(buf) in memo:
                    continue
                memo.add(id(buf))
                full_name = f"{mod_prefix}.{name}" if mod_prefix else name
                yield full_name, buf

    def buffers(self, *, recurse: bool = True) -> Iterator[Tensor]:
        """Yield all unique persistent buffers."""
        for _, buf in self.named_buffers(recurse=recurse):
            yield buf

    # ------------------------------------------------------------------
    # Traversal & Inspection
    # ------------------------------------------------------------------
    def named_children(self) -> Iterator[tuple[str, Module]]:
        """Yield immediate child ``(name, module)`` pairs."""
        yield from self._modules.items()

    def children(self) -> Iterator[Module]:
        """Yield immediate child modules."""
        for _, module in self.named_children():
            yield module

    def named_modules(
        self,
        memo: set[int] | None = None,
        prefix: str = "",
    ) -> Iterator[tuple[str, Module]]:
        """Yield unique ``(name, module)`` pairs recursively."""
        if memo is None:
            memo = set()
        if id(self) in memo:
            return
        memo.add(id(self))
        yield prefix, self
        for name, module in self._modules.items():
            sub_prefix = f"{prefix}.{name}" if prefix else name
            yield from module.named_modules(memo=memo, prefix=sub_prefix)

    def modules(self) -> Iterator[Module]:
        """Yield all unique modules in the hierarchy (including ``self``)."""
        for _, module in self.named_modules():
            yield module

    def named_parameters(
        self,
        *,
        prefix: str = "",
        recurse: bool = True,
    ) -> Iterator[tuple[str, Parameter]]:
        """Yield unique ``(name, parameter)`` pairs (shared params yielded once)."""
        memo: set[int] = set()
        modules_iter: Iterator[tuple[str, Module]]
        if recurse:
            modules_iter = self.named_modules(prefix=prefix)
        else:
            modules_iter = iter([(prefix, self)])
        for mod_prefix, mod in modules_iter:
            for name, param in mod._parameters.items():
                if param is None or id(param) in memo:
                    continue
                memo.add(id(param))
                full_name = f"{mod_prefix}.{name}" if mod_prefix else name
                yield full_name, param

    def parameters(self, *, recurse: bool = True) -> Iterator[Parameter]:
        """Yield all unique parameters (shared parameters yielded once)."""
        for _, param in self.named_parameters(recurse=recurse):
            yield param

    def count_parameters(self, *, only_trainable: bool = False) -> int:
        """Return total number of scalar elements across unique parameters."""
        total = 0
        for param in self.parameters():
            if only_trainable and not param.requires_grad:
                continue
            total += param.size
        return total

    # ------------------------------------------------------------------
    # Mode & Gradient Controls
    # ------------------------------------------------------------------
    def train(self, mode: bool = True) -> Module:
        """Recursively set training mode on this module and all submodules."""
        self.training = bool(mode)
        for child in self._modules.values():
            child.train(mode)
        return self

    def eval(self) -> Module:
        """Recursively set evaluation mode (``training = False``)."""
        return self.train(False)

    def zero_grad(self) -> None:
        """Clear ``.grad`` on every unique parameter in this module."""
        for param in self.parameters():
            param.zero_grad()

    # ------------------------------------------------------------------
    # State Management
    # ------------------------------------------------------------------
    def state_dict(self) -> dict[str, np.ndarray[Any, Any]]:
        """Return dotted parameter & buffer names mapped to defensive copies."""
        state: dict[str, np.ndarray[Any, Any]] = {
            name: param.numpy(copy=True) for name, param in self.named_parameters()
        }
        for name, buf in self.named_buffers():
            state[name] = buf.numpy(copy=True)
        return state

    def load_state_dict(
        self,
        state: Mapping[str, np.ndarray[Any, Any] | Tensor],
        *,
        strict: bool = True,
    ) -> tuple[list[str], list[str]]:
        """Load parameters & buffers atomically after validating all entries.

        No parameter or buffer is modified if validation fails.
        """
        current_params = dict(self.named_parameters())
        current_buffers = dict(self.named_buffers())
        expected_keys = {**current_params, **current_buffers}
        missing_keys = [k for k in expected_keys if k not in state]
        unexpected_keys = [k for k in state if k not in expected_keys]

        if strict and (missing_keys or unexpected_keys):
            parts: list[str] = []
            if missing_keys:
                parts.append(f"missing keys: {missing_keys}")
            if unexpected_keys:
                parts.append(f"unexpected keys: {unexpected_keys}")
            raise ConfigurationError(f"Error loading state_dict: {'; '.join(parts)}.")

        # Validate every matching key before applying any update.
        validated_params: list[tuple[Parameter, np.ndarray[Any, Any]]] = []
        validated_buffers: list[tuple[Tensor, np.ndarray[Any, Any]]] = []
        for name, target in expected_keys.items():
            if name not in state:
                continue
            raw = state[name]
            arr = raw._data if isinstance(raw, Tensor) else raw
            if not isinstance(arr, np.ndarray):
                raise DTypeError(
                    f"State entry {name!r} must be a Tensor or NumPy ndarray, "
                    f"got {type(raw).__name__}."
                )
            if arr.shape != target.shape:
                raise ShapeError(
                    f"Shape mismatch for {name!r}: expected {target.shape}, "
                    f"got {arr.shape}."
                )
            if arr.dtype != target.dtype:
                raise DTypeError(
                    f"DType mismatch for {name!r}: expected {target.dtype.name!r}, "
                    f"got {arr.dtype.name!r}."
                )
            if isinstance(target, Parameter):
                validated_params.append((target, arr))
            else:
                validated_buffers.append((target, arr))

        for param, arr in validated_params:
            param.set_data(arr)
        for buf, arr in validated_buffers:
            buf._data = arr.copy()

        return missing_keys, unexpected_keys

    # ------------------------------------------------------------------
    # Forward & Representation
    # ------------------------------------------------------------------
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Define module forward computation (override in subclasses)."""
        raise NotImplementedError(f"{type(self).__name__} must implement forward().")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def extra_repr(self) -> str:
        """Extra representation string for subclasses."""
        return ""

    def __repr__(self) -> str:
        extra = self.extra_repr()
        if not self._modules:
            return f"{type(self).__name__}({extra})"
        lines = [f"{type(self).__name__}("]
        for name, mod in self._modules.items():
            mod_str = repr(mod).replace("\n", "\n  ")
            lines.append(f"  ({name}): {mod_str}")
        lines.append(")")
        return "\n".join(lines)
