"""Neural network containers: Sequential, ModuleList, and ParameterList."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, overload

from tensorix.exceptions import ConfigurationError, DTypeError
from tensorix.nn.module import Module
from tensorix.nn.parameter import Parameter

__all__ = ["ModuleList", "ParameterList", "Sequential"]


class Sequential(Module):
    """Ordered container passing the output of each module into the next."""

    def __init__(self, *modules: Module) -> None:
        super().__init__()
        for idx, mod in enumerate(modules):
            self.add_module(str(idx), mod)

    def append(self, module: Module) -> Sequential:
        """Append a module to the end of the sequence."""
        self.add_module(str(len(self._modules)), module)
        return self

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())

    @overload
    def __getitem__(self, index: int) -> Module: ...

    @overload
    def __getitem__(self, index: slice) -> Sequential: ...

    def __getitem__(self, index: int | slice) -> Module | Sequential:
        items = list(self._modules.values())
        if isinstance(index, slice):
            return Sequential(*items[index])
        return items[index]

    def forward(self, x: Any) -> Any:
        out = x
        for mod in self._modules.values():
            out = mod(out)
        return out


class ModuleList(Module):
    """Holds submodules in an ordered list with full parameter registration."""

    def __init__(self, modules: Iterable[Module] | None = None) -> None:
        super().__init__()
        if modules is not None:
            self.extend(modules)

    def append(self, module: Module) -> ModuleList:
        """Append a module to the list."""
        self.add_module(str(len(self._modules)), module)
        return self

    def extend(self, modules: Iterable[Module]) -> ModuleList:
        """Append all modules from an iterable."""
        for mod in modules:
            self.append(mod)
        return self

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())

    def __getitem__(self, index: int) -> Module:
        items = list(self._modules.values())
        return items[index]

    def __setitem__(self, index: int, module: Module) -> None:
        if not isinstance(module, Module):
            raise ConfigurationError(
                f"ModuleList entries must be Modules, got {type(module).__name__}."
            )
        keys = list(self._modules.keys())
        key = keys[index]
        self.add_module(key, module)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("ModuleList has no forward(); iterate explicitly.")


class ParameterList(Module):
    """Holds Parameters in an ordered list with full registration."""

    def __init__(self, parameters: Iterable[Parameter] | None = None) -> None:
        super().__init__()
        if parameters is not None:
            self.extend(parameters)

    def append(self, param: Parameter) -> ParameterList:
        """Append a parameter to the list."""
        if not isinstance(param, Parameter):
            raise DTypeError(
                f"ParameterList entries must be Parameters, got {type(param).__name__}."
            )
        self.register_parameter(str(len(self._parameters)), param)
        return self

    def extend(self, parameters: Iterable[Parameter]) -> ParameterList:
        """Append all parameters from an iterable."""
        for param in parameters:
            self.append(param)
        return self

    def __len__(self) -> int:
        return len(self._parameters)

    def __iter__(self) -> Iterator[Parameter]:
        for param in self._parameters.values():
            if param is not None:
                yield param

    def __getitem__(self, index: int) -> Parameter:
        items = [p for p in self._parameters.values() if p is not None]
        return items[index]

    def __setitem__(self, index: int, param: Parameter) -> None:
        if not isinstance(param, Parameter):
            raise DTypeError(
                f"ParameterList entries must be Parameters, got {type(param).__name__}."
            )
        keys = list(self._parameters.keys())
        key = keys[index]
        self.register_parameter(key, param)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "ParameterList has no forward(); access parameters explicitly."
        )
