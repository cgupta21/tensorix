"""Allowlisted model specification validation, parameter counting, and building."""

from __future__ import annotations

from typing import Any

import tensorix as tx
from tensorix import nn
from tensorix.exceptions import ConfigurationError

__all__ = ["ALLOWED_LAYERS", "build_model_from_spec", "validate_model_spec"]

ALLOWED_LAYERS = frozenset(
    {
        "Linear",
        "Conv2d",
        "MaxPool2d",
        "AvgPool2d",
        "AdaptiveAvgPool2d",
        "Flatten",
        "Identity",
        "ReLU",
        "LeakyReLU",
        "Sigmoid",
        "Tanh",
        "GELU",
        "Softmax",
        "LogSoftmax",
        "Dropout",
        "Dropout2d",
        "BatchNorm1d",
        "BatchNorm2d",
        "LayerNorm",
    }
)


def _build_layer(spec: dict[str, Any], rng: Any) -> nn.Module:
    ltype = spec.get("type")
    params = spec.get("params") or {}
    if ltype not in ALLOWED_LAYERS:
        raise ConfigurationError(f"Layer type {ltype!r} is not in the allowlist.")
    if ltype == "Linear":
        return nn.Linear(
            int(params["in_features"]),
            int(params["out_features"]),
            bias=bool(params.get("bias", True)),
            generator=rng,
        )
    if ltype == "Conv2d":
        return nn.Conv2d(
            int(params["in_channels"]),
            int(params["out_channels"]),
            kernel_size=params["kernel_size"],
            stride=params.get("stride", 1),
            padding=params.get("padding", 0),
            bias=bool(params.get("bias", True)),
            generator=rng,
        )
    if ltype == "MaxPool2d":
        return nn.MaxPool2d(
            kernel_size=params["kernel_size"],
            stride=params.get("stride"),
            padding=params.get("padding", 0),
        )
    if ltype == "AvgPool2d":
        return nn.AvgPool2d(
            kernel_size=params["kernel_size"],
            stride=params.get("stride"),
            padding=params.get("padding", 0),
        )
    if ltype == "AdaptiveAvgPool2d":
        return nn.AdaptiveAvgPool2d(output_size=params["output_size"])
    if ltype == "Flatten":
        return nn.Flatten(
            start_dim=int(params.get("start_dim", 1)),
            end_dim=int(params.get("end_dim", -1)),
        )
    if ltype == "Identity":
        return nn.Identity()
    if ltype == "ReLU":
        return nn.ReLU()
    if ltype == "LeakyReLU":
        return nn.LeakyReLU(negative_slope=float(params.get("negative_slope", 0.01)))
    if ltype == "Sigmoid":
        return nn.Sigmoid()
    if ltype == "Tanh":
        return nn.Tanh()
    if ltype == "GELU":
        return nn.GELU(approximate=str(params.get("approximate", "tanh")))
    if ltype == "Softmax":
        return nn.Softmax(axis=int(params.get("axis", -1)))
    if ltype == "LogSoftmax":
        return nn.LogSoftmax(axis=int(params.get("axis", -1)))
    if ltype == "Dropout":
        return nn.Dropout(p=float(params.get("p", 0.5)))
    if ltype == "Dropout2d":
        return nn.Dropout2d(p=float(params.get("p", 0.5)))
    if ltype == "BatchNorm1d":
        return nn.BatchNorm1d(int(params["num_features"]))
    if ltype == "BatchNorm2d":
        return nn.BatchNorm2d(int(params["num_features"]))
    return nn.LayerNorm(params["normalized_shape"])


def build_model_from_spec(spec: dict[str, Any], *, seed: int = 42) -> nn.Sequential:
    raw_layers = spec.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise ConfigurationError("Architecture must contain a non-empty 'layers' list.")
    rng = tx.create_generator(seed)
    layers = [_build_layer(item, rng) for item in raw_layers]
    return nn.Sequential(*layers)


def validate_model_spec(
    spec: dict[str, Any], *, max_parameters: int = 5_000_000
) -> dict[str, Any]:
    model = build_model_from_spec(spec)
    param_count = model.count_parameters()
    if param_count > max_parameters:
        raise ConfigurationError(
            f"Parameter count ({param_count}) exceeds limit ({max_parameters})."
        )
    output_shape: list[int] | None = None
    in_shape = spec.get("input_shape")
    if in_shape is not None:
        sample = tx.zeros(tuple(int(d) for d in in_shape), dtype=tx.FLOAT32)
        model.eval()
        with tx.no_grad():
            out = model(sample)
        output_shape = list(out.shape)
    return {
        "valid": True,
        "param_count": param_count,
        "layer_count": len(model),
        "output_shape": output_shape,
        "summary": repr(model),
    }
