"""Optimizer base class with parameter groups and validated state restoration."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from tensorix.core.tensor import Tensor
from tensorix.exceptions import (
    AutogradError,
    ConfigurationError,
    DTypeError,
    ShapeError,
)
from tensorix.nn.parameter import Parameter

__all__ = ["Optimizer"]


class Optimizer:
    """Base class for all TENSORIX optimization algorithms."""

    param_groups: list[dict[str, Any]]
    state: dict[int, dict[str, Any]]
    defaults: dict[str, Any]

    def __init__(
        self,
        params: Iterable[Parameter] | Iterable[dict[str, Any]],
        defaults: dict[str, Any],
    ) -> None:
        self.defaults = dict(defaults)
        self.state = {}
        self.param_groups = []

        raw_list = list(params)
        if not raw_list:
            raise ConfigurationError("Optimizer got an empty parameter list.")

        seen_ids: set[int] = set()
        if isinstance(raw_list[0], dict):
            for group in raw_list:
                self._add_validated_group(group, seen_ids)  # type: ignore[arg-type]
        else:
            self._add_validated_group({"params": raw_list}, seen_ids)

    def _add_validated_group(
        self,
        group: Mapping[str, Any],
        seen_ids: set[int],
    ) -> None:
        if "params" not in group:
            raise ConfigurationError(
                "Each parameter group must contain a 'params' key."
            )
        group_params: list[Parameter] = []
        for param in group["params"]:
            if not isinstance(param, Parameter):
                raise DTypeError(
                    f"Optimizer expects Parameter objects, got {type(param).__name__}."
                )
            if not param.is_leaf:
                raise AutogradError("Can only optimize leaf Parameter tensors.")
            if not np.issubdtype(param.dtype, np.floating):
                raise DTypeError(
                    f"Optimizer requires floating-point Parameters, "
                    f"got {param.dtype.name!r}."
                )
            pid = id(param)
            if pid in seen_ids:
                raise ConfigurationError(
                    "Duplicate Parameter detected in optimizer parameter groups."
                )
            seen_ids.add(pid)
            group_params.append(param)

        if not group_params:
            raise ConfigurationError("Parameter group contains no parameters.")

        resolved_group: dict[str, Any] = dict(self.defaults)
        for key, value in group.items():
            if key != "params":
                resolved_group[key] = value
        resolved_group["params"] = group_params
        self.validate_group(resolved_group)
        self.param_groups.append(resolved_group)

    def validate_group(self, group: dict[str, Any]) -> None:
        """Override in subclasses to validate per-group hyperparameters."""

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        """Clear gradients for all managed parameters."""
        for group in self.param_groups:
            for param in group["params"]:
                if set_to_none:
                    param.zero_grad()
                elif param.grad is not None:
                    param._grad = Tensor._from_validated_ndarray(
                        np.zeros(param.shape, dtype=param.dtype),
                        device=param.device,
                    )

    def step(self) -> None:
        """Perform a single optimization step (override in subclasses)."""
        raise NotImplementedError(f"{type(self).__name__} must implement step().")

    def state_dict(self) -> dict[str, Any]:
        """Return a defensively copied optimizer state dictionary."""
        id_to_index: dict[int, int] = {}
        flat_index = 0
        packed_groups: list[dict[str, Any]] = []
        for group in self.param_groups:
            indices: list[int] = []
            for param in group["params"]:
                pid = id(param)
                id_to_index[pid] = flat_index
                indices.append(flat_index)
                flat_index += 1
            packed = {k: v for k, v in group.items() if k != "params"}
            packed["params"] = indices
            packed_groups.append(packed)

        packed_state: dict[int, dict[str, Any]] = {}
        for pid, entry in self.state.items():
            if pid not in id_to_index:
                continue
            idx = id_to_index[pid]
            copied_entry: dict[str, Any] = {}
            for k, v in entry.items():
                copied_entry[k] = v.copy() if isinstance(v, np.ndarray) else v
            packed_state[idx] = copied_entry

        return {
            "state": packed_state,
            "param_groups": packed_groups,
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Validate and atomically restore optimizer state and hyperparameters."""
        if "state" not in state_dict or "param_groups" not in state_dict:
            raise ConfigurationError(
                "state_dict must contain 'state' and 'param_groups' keys."
            )
        saved_groups = state_dict["param_groups"]
        saved_state = state_dict["state"]
        if len(saved_groups) != len(self.param_groups):
            raise ConfigurationError(
                f"Loaded state_dict has {len(saved_groups)} param groups, "
                f"expected {len(self.param_groups)}."
            )

        index_to_param: dict[int, Parameter] = {}
        flat_index = 0
        validated_groups: list[dict[str, Any]] = []
        for current, saved in zip(self.param_groups, saved_groups, strict=True):
            if len(saved.get("params", [])) != len(current["params"]):
                raise ConfigurationError(
                    "Loaded state_dict parameter group size does not match optimizer."
                )
            merged: dict[str, Any] = {k: v for k, v in saved.items() if k != "params"}
            merged["params"] = list(current["params"])
            self.validate_group(merged)
            validated_groups.append(merged)
            for param in current["params"]:
                index_to_param[flat_index] = param
                flat_index += 1

        new_state: dict[int, dict[str, Any]] = {}
        for idx, entry in saved_state.items():
            int_idx = int(idx)
            if int_idx not in index_to_param:
                raise ConfigurationError(
                    f"state_dict references unknown parameter index {idx!r}."
                )
            param = index_to_param[int_idx]
            copied_entry: dict[str, Any] = {}
            for k, v in entry.items():
                if isinstance(v, np.ndarray):
                    if v.shape != param.shape:
                        raise ShapeError(
                            f"Optimizer state {k!r} shape {v.shape} does not match "
                            f"parameter shape {param.shape}."
                        )
                    if v.dtype != param.dtype:
                        raise DTypeError(
                            f"Optimizer state {k!r} dtype {v.dtype.name!r} does not "
                            f"match parameter dtype {param.dtype.name!r}."
                        )
                    copied_entry[k] = v.copy()
                else:
                    copied_entry[k] = v
            new_state[id(param)] = copied_entry

        self.param_groups = validated_groups
        self.state = new_state
