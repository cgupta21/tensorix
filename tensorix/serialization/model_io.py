"""Safe, versioned model serialization (JSON + NPZ, allow_pickle=False).

No pickle, eval, or dynamic imports from metadata are used.
Only registered built-in layers and Sequential containers are supported;
custom Module subclasses are rejected explicitly with SerializationError.
"""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from tensorix.exceptions import SerializationError
from tensorix.nn import (
    GELU,
    AdaptiveAvgPool2d,
    AvgPool2d,
    BatchNorm1d,
    BatchNorm2d,
    Conv2d,
    Dropout,
    Dropout2d,
    Flatten,
    Identity,
    LayerNorm,
    LeakyReLU,
    Linear,
    LogSoftmax,
    MaxPool2d,
    Module,
    ReLU,
    Sequential,
    Sigmoid,
    Softmax,
    Tanh,
)

__all__ = [
    "DEFAULT_MAX_MODEL_BYTES",
    "MODEL_SCHEMA_VERSION",
    "load_model",
    "save_model",
]

MODEL_SCHEMA_VERSION = 1
DEFAULT_MAX_MODEL_BYTES = 512 * 1024 * 1024  # 512 MiB safety cap


def _serialize_architecture(module: Module) -> dict[str, Any]:
    """Encode a supported built-in module into a pure JSON config dict."""
    if isinstance(module, Sequential):
        return {
            "type": "Sequential",
            "layers": [_serialize_architecture(child) for child in module],
        }
    if isinstance(module, Linear):
        return {
            "type": "Linear",
            "in_features": module.in_features,
            "out_features": module.out_features,
            "bias": module.bias is not None,
            "dtype": module.weight.dtype.name,
        }
    if isinstance(module, Conv2d):
        return {
            "type": "Conv2d",
            "in_channels": module.in_channels,
            "out_channels": module.out_channels,
            "kernel_size": list(module.kernel_size),
            "stride": list(module.stride),
            "padding": list(module.padding),
            "bias": module.bias is not None,
            "dtype": module.weight.dtype.name,
        }
    if isinstance(module, MaxPool2d):
        return {
            "type": "MaxPool2d",
            "kernel_size": list(module.kernel_size),
            "stride": list(module.stride),
            "padding": list(module.padding),
        }
    if isinstance(module, AvgPool2d):
        return {
            "type": "AvgPool2d",
            "kernel_size": list(module.kernel_size),
            "stride": list(module.stride),
            "padding": list(module.padding),
        }
    if isinstance(module, AdaptiveAvgPool2d):
        return {"type": "AdaptiveAvgPool2d", "output_size": list(module.output_size)}
    if isinstance(module, Flatten):
        return {
            "type": "Flatten",
            "start_dim": module.start_dim,
            "end_dim": module.end_dim,
        }
    if isinstance(module, Identity):
        return {"type": "Identity"}
    if isinstance(module, ReLU):
        return {"type": "ReLU"}
    if isinstance(module, LeakyReLU):
        return {"type": "LeakyReLU", "negative_slope": module.negative_slope}
    if isinstance(module, Sigmoid):
        return {"type": "Sigmoid"}
    if isinstance(module, Tanh):
        return {"type": "Tanh"}
    if isinstance(module, GELU):
        return {"type": "GELU", "approximate": module.approximate}
    if isinstance(module, Softmax):
        return {"type": "Softmax", "axis": module.axis}
    if isinstance(module, LogSoftmax):
        return {"type": "LogSoftmax", "axis": module.axis}
    if isinstance(module, Dropout):
        return {"type": "Dropout", "p": module.p}
    if isinstance(module, Dropout2d):
        return {"type": "Dropout2d", "p": module.p}
    if isinstance(module, BatchNorm1d):
        return {
            "type": "BatchNorm1d",
            "num_features": module.num_features,
            "eps": module.eps,
            "momentum": module.momentum,
            "affine": module.affine,
            "dtype": module.running_mean.dtype.name,
        }
    if isinstance(module, BatchNorm2d):
        return {
            "type": "BatchNorm2d",
            "num_features": module.num_features,
            "eps": module.eps,
            "momentum": module.momentum,
            "affine": module.affine,
            "dtype": module.running_mean.dtype.name,
        }
    if isinstance(module, LayerNorm):
        return {
            "type": "LayerNorm",
            "normalized_shape": list(module.normalized_shape),
            "eps": module.eps,
            "affine": module.affine,
            "dtype": (
                module.weight.dtype.name if module.weight is not None else "float32"
            ),
        }
    raise SerializationError(
        f"Unsupported module type for safe model serialization: "
        f"{type(module).__name__!r}."
    )


def _deserialize_architecture(spec: dict[str, Any]) -> Module:
    """Reconstruct a built-in module strictly from an explicit allowlist."""
    if not isinstance(spec, dict) or "type" not in spec:
        raise SerializationError("Invalid architecture specification.")
    mtype = spec["type"]
    if mtype == "Sequential":
        return Sequential(*[_deserialize_architecture(sub) for sub in spec["layers"]])
    if mtype == "Linear":
        return Linear(
            int(spec["in_features"]),
            int(spec["out_features"]),
            bias=bool(spec["bias"]),
            dtype=str(spec.get("dtype", "float32")),
        )
    if mtype == "Conv2d":
        return Conv2d(
            int(spec["in_channels"]),
            int(spec["out_channels"]),
            kernel_size=(int(spec["kernel_size"][0]), int(spec["kernel_size"][1])),
            stride=(int(spec["stride"][0]), int(spec["stride"][1])),
            padding=(int(spec["padding"][0]), int(spec["padding"][1])),
            bias=bool(spec["bias"]),
            dtype=str(spec.get("dtype", "float32")),
        )
    if mtype == "MaxPool2d":
        return MaxPool2d(
            kernel_size=(int(spec["kernel_size"][0]), int(spec["kernel_size"][1])),
            stride=(int(spec["stride"][0]), int(spec["stride"][1])),
            padding=(int(spec["padding"][0]), int(spec["padding"][1])),
        )
    if mtype == "AvgPool2d":
        return AvgPool2d(
            kernel_size=(int(spec["kernel_size"][0]), int(spec["kernel_size"][1])),
            stride=(int(spec["stride"][0]), int(spec["stride"][1])),
            padding=(int(spec["padding"][0]), int(spec["padding"][1])),
        )
    if mtype == "AdaptiveAvgPool2d":
        return AdaptiveAvgPool2d(
            (int(spec["output_size"][0]), int(spec["output_size"][1]))
        )
    if mtype == "Flatten":
        return Flatten(
            start_dim=int(spec.get("start_dim", 1)),
            end_dim=int(spec.get("end_dim", -1)),
        )
    if mtype == "Identity":
        return Identity()
    if mtype == "ReLU":
        return ReLU()
    if mtype == "LeakyReLU":
        return LeakyReLU(negative_slope=float(spec.get("negative_slope", 0.01)))
    if mtype == "Sigmoid":
        return Sigmoid()
    if mtype == "Tanh":
        return Tanh()
    if mtype == "GELU":
        return GELU(approximate=str(spec.get("approximate", "tanh")))
    if mtype == "Softmax":
        return Softmax(axis=int(spec.get("axis", -1)))
    if mtype == "LogSoftmax":
        return LogSoftmax(axis=int(spec.get("axis", -1)))
    if mtype == "Dropout":
        return Dropout(p=float(spec.get("p", 0.5)))
    if mtype == "Dropout2d":
        return Dropout2d(p=float(spec.get("p", 0.5)))
    if mtype == "BatchNorm1d":
        return BatchNorm1d(
            int(spec["num_features"]),
            eps=float(spec.get("eps", 1e-5)),
            momentum=float(spec.get("momentum", 0.1)),
            affine=bool(spec.get("affine", True)),
            dtype=str(spec.get("dtype", "float32")),
        )
    if mtype == "BatchNorm2d":
        return BatchNorm2d(
            int(spec["num_features"]),
            eps=float(spec.get("eps", 1e-5)),
            momentum=float(spec.get("momentum", 0.1)),
            affine=bool(spec.get("affine", True)),
            dtype=str(spec.get("dtype", "float32")),
        )
    if mtype == "LayerNorm":
        return LayerNorm(
            tuple(int(d) for d in spec["normalized_shape"]),
            eps=float(spec.get("eps", 1e-5)),
            affine=bool(spec.get("affine", True)),
            dtype=str(spec.get("dtype", "float32")),
        )
    raise SerializationError(f"Unsupported layer type {mtype!r} in model metadata.")


def save_model(model: Module, path: str | Path) -> Path:
    """Atomically save a built-in model architecture, params, and buffers."""
    model_dir = Path(path)
    model_dir.mkdir(parents=True, exist_ok=True)
    arch = _serialize_architecture(model)
    state = model.state_dict()
    manifest = {
        name: {"shape": list(arr.shape), "dtype": arr.dtype.name}
        for name, arr in state.items()
    }
    metadata: dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "architecture": arch,
        "array_manifest": manifest,
        "training": bool(model.training),
    }

    meta_target = model_dir / "model.json"
    arr_target = model_dir / "weights.npz"

    fd_m, tmp_m_str = tempfile.mkstemp(dir=model_dir, suffix=".tmp")
    tmp_m = Path(tmp_m_str)
    try:
        with os.fdopen(fd_m, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)
    except Exception:
        tmp_m.unlink(missing_ok=True)
        raise

    fd_a, tmp_a_str = tempfile.mkstemp(dir=model_dir, suffix=".npz.tmp")
    os.close(fd_a)
    tmp_a = Path(tmp_a_str)
    try:
        with tmp_a.open("wb") as fh:
            savez_fn: Any = np.savez
            savez_fn(fh, **state)
    except Exception:
        tmp_m.unlink(missing_ok=True)
        tmp_a.unlink(missing_ok=True)
        raise

    os.replace(tmp_m, meta_target)
    os.replace(tmp_a, arr_target)
    return model_dir


def _validate_npz_archive(arr_path: Path, max_bytes: int) -> None:
    """Reject corrupted, path-traversal, or oversized uncompressed NPZ archives."""
    try:
        with zipfile.ZipFile(arr_path, "r") as zf:
            total_uncompressed = 0
            for info in zf.infolist():
                member = info.filename
                if (
                    member.startswith(("/", "\\"))
                    or ".." in Path(member).parts
                    or "\\" in member
                ):
                    raise SerializationError(f"Unsafe archive member path: {member!r}.")
                if info.file_size < 0:
                    raise SerializationError("Invalid negative archive member size.")
                total_uncompressed += info.file_size
                if total_uncompressed > max_bytes:
                    raise SerializationError(
                        "Decompressed archive size exceeds maximum allowed limit."
                    )
    except SerializationError:
        raise
    except (zipfile.BadZipFile, OSError) as exc:
        raise SerializationError(f"Invalid NPZ archive: {exc}") from exc


def load_model(
    path: str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_MODEL_BYTES,
) -> Module:
    """Validate and safely load a built-in model saved via :func:`save_model`."""
    model_dir = Path(path)
    meta_path = model_dir / "model.json"
    arr_path = model_dir / "weights.npz"
    if not meta_path.is_file() or not arr_path.is_file():
        raise SerializationError(f"Incomplete model directory: {model_dir}")
    meta_size = meta_path.stat().st_size
    arr_size = arr_path.stat().st_size
    if meta_size + arr_size > max_bytes:
        raise SerializationError("Model artifact exceeds maximum allowed size.")

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SerializationError(f"Invalid model metadata JSON: {exc}") from exc

    if metadata.get("schema_version") != MODEL_SCHEMA_VERSION:
        raise SerializationError(
            f"Unsupported model schema version {metadata.get('schema_version')!r}."
        )
    if "architecture" not in metadata or "array_manifest" not in metadata:
        raise SerializationError("Model metadata missing architecture or manifest.")

    _validate_npz_archive(arr_path, max_bytes - meta_size)
    model = _deserialize_architecture(metadata["architecture"])
    manifest: dict[str, dict[str, Any]] = metadata["array_manifest"]

    try:
        with np.load(arr_path, allow_pickle=False) as archive:
            loaded: dict[str, np.ndarray[Any, Any]] = {}
            for name, spec in manifest.items():
                if name not in archive.files:
                    raise SerializationError(f"Missing weight array {name!r}.")
                arr = np.asarray(archive[name]).copy()
                if list(arr.shape) != spec["shape"]:
                    raise SerializationError(f"Weight {name!r} shape mismatch.")
                if arr.dtype.name != spec["dtype"]:
                    raise SerializationError(f"Weight {name!r} dtype mismatch.")
                loaded[name] = arr
    except SerializationError:
        raise
    except Exception as exc:
        raise SerializationError(f"Failed to read model weights: {exc}") from exc

    try:
        model.load_state_dict(loaded, strict=True)
    except Exception as exc:
        raise SerializationError(f"Model state incompatible: {exc}") from exc

    model.train(bool(metadata.get("training", False)))
    return model
