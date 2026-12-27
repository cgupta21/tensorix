"""Versioned, pickle-free JSON + NumPy checkpoint persistence.

Format
------
A checkpoint directory contains:
  - ``metadata.json``: schema version, epoch, history, optimizer param groups,
    scheduler state, RNG bit-generator state, DataLoader state, and array
    manifest (shape & dtype for every saved array).
  - ``arrays.npz``: model parameters and optimizer state arrays saved via
    ``np.savez`` and always loaded with ``allow_pickle=False``.

Resume Boundary & Determinism
-----------------------------
Checkpoints support **epoch-boundary resume**. Restoring model, optimizer,
scheduler, RNG, and DataLoader state allows uninterrupted and resumed training
runs to match identically across subsequent epochs.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from tensorix.data.dataloader import DataLoader
from tensorix.exceptions import SerializationError
from tensorix.nn.module import Module
from tensorix.optim.base import Optimizer
from tensorix.optim.schedulers import LRScheduler
from tensorix.serialization.model_io import _validate_npz_archive
from tensorix.utils.random import get_generator, get_seed, set_seed

__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "DEFAULT_MAX_CHECKPOINT_BYTES",
    "load_checkpoint",
    "save_checkpoint",
]

CHECKPOINT_SCHEMA_VERSION = 1
DEFAULT_MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024  # 512 MiB safety cap


def _serialize_rng_state() -> dict[str, Any]:
    gen = get_generator()
    raw = gen.bit_generator.state
    return {
        "seed": get_seed(),
        "bit_generator": raw["bit_generator"],
        "state": {
            "state": str(raw["state"]["state"]),
            "inc": str(raw["state"]["inc"]),
        },
        "has_uint32": int(raw["has_uint32"]),
        "uinteger": int(raw["uinteger"]),
    }


def _restore_rng_state(rng_meta: dict[str, Any]) -> None:
    seed = rng_meta.get("seed")
    if seed is not None:
        set_seed(int(seed))
    gen = get_generator()
    gen.bit_generator.state = {
        "bit_generator": str(rng_meta["bit_generator"]),
        "state": {
            "state": int(rng_meta["state"]["state"]),
            "inc": int(rng_meta["state"]["inc"]),
        },
        "has_uint32": int(rng_meta["has_uint32"]),
        "uinteger": int(rng_meta["uinteger"]),
    }


def save_checkpoint(
    path: str | Path,
    *,
    model: Module,
    optimizer: Optimizer,
    completed_epoch: int,
    history: dict[str, Any] | None = None,
    scheduler: LRScheduler | None = None,
    dataloader: DataLoader | None = None,
) -> Path:
    """Atomically save a versioned, pickle-free training checkpoint directory."""
    ckpt_dir = Path(path)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray[Any, Any]] = {}
    manifest: dict[str, dict[str, Any]] = {}

    model_keys: list[str] = []
    for name, arr in model.state_dict().items():
        key = f"model::{name}"
        arrays[key] = arr.copy()
        manifest[key] = {"shape": list(arr.shape), "dtype": arr.dtype.name}
        model_keys.append(name)

    opt_raw = optimizer.state_dict()
    opt_state_meta: dict[str, dict[str, Any]] = {}
    for idx, entry in opt_raw["state"].items():
        entry_meta: dict[str, Any] = {}
        for k, v in entry.items():
            if isinstance(v, np.ndarray):
                key = f"optim::{idx}::{k}"
                arrays[key] = v.copy()
                manifest[key] = {"shape": list(v.shape), "dtype": v.dtype.name}
                entry_meta[k] = {"__array_key__": key}
            else:
                entry_meta[k] = v
        opt_state_meta[str(idx)] = entry_meta

    metadata: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "completed_epoch": int(completed_epoch),
        "history": history if history is not None else {},
        "model_keys": model_keys,
        "optimizer_param_groups": opt_raw["param_groups"],
        "optimizer_state_meta": opt_state_meta,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "rng_state": _serialize_rng_state(),
        "dataloader_state": (
            dataloader.state_dict() if dataloader is not None else None
        ),
        "array_manifest": manifest,
    }

    # Write to temporary files inside ckpt_dir then atomically replace targets.
    meta_target = ckpt_dir / "metadata.json"
    arr_target = ckpt_dir / "arrays.npz"

    fd_meta, tmp_meta_str = tempfile.mkstemp(dir=ckpt_dir, suffix=".tmp")
    tmp_meta = Path(tmp_meta_str)
    try:
        with os.fdopen(fd_meta, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)
    except Exception:
        tmp_meta.unlink(missing_ok=True)
        raise

    fd_arr, tmp_arr_str = tempfile.mkstemp(dir=ckpt_dir, suffix=".npz.tmp")
    os.close(fd_arr)
    tmp_arr = Path(tmp_arr_str)
    try:
        with tmp_arr.open("wb") as fh:
            savez_fn: Any = np.savez
            savez_fn(fh, **arrays)
    except Exception:
        tmp_meta.unlink(missing_ok=True)
        tmp_arr.unlink(missing_ok=True)
        raise

    os.replace(tmp_meta, meta_target)
    os.replace(tmp_arr, arr_target)
    return ckpt_dir


def load_checkpoint(
    path: str | Path,
    *,
    model: Module,
    optimizer: Optimizer,
    scheduler: LRScheduler | None = None,
    dataloader: DataLoader | None = None,
    max_bytes: int = DEFAULT_MAX_CHECKPOINT_BYTES,
) -> dict[str, Any]:
    """Validate and atomically restore a pickle-free training checkpoint."""
    ckpt_dir = Path(path)
    meta_path = ckpt_dir / "metadata.json"
    arr_path = ckpt_dir / "arrays.npz"

    if not meta_path.is_file() or not arr_path.is_file():
        raise SerializationError(f"Incomplete checkpoint directory: {ckpt_dir}")

    meta_size = meta_path.stat().st_size
    arr_size = arr_path.stat().st_size
    if meta_size + arr_size > max_bytes:
        raise SerializationError(
            f"Checkpoint size ({meta_size + arr_size} bytes) exceeds "
            f"limit ({max_bytes} bytes)."
        )

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SerializationError(f"Invalid checkpoint metadata JSON: {exc}") from exc

    if not isinstance(metadata, dict):
        raise SerializationError("Checkpoint metadata must be a JSON object.")

    required_keys = (
        "schema_version",
        "completed_epoch",
        "model_keys",
        "optimizer_param_groups",
        "optimizer_state_meta",
        "array_manifest",
    )
    for key in required_keys:
        if key not in metadata:
            raise SerializationError(f"Checkpoint metadata missing key {key!r}.")

    if metadata["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise SerializationError(
            f"Unsupported checkpoint schema version {metadata['schema_version']!r}."
        )

    _validate_npz_archive(arr_path, max_bytes - meta_size)
    manifest: dict[str, dict[str, Any]] = metadata["array_manifest"]
    try:
        with np.load(arr_path, allow_pickle=False) as archive:
            loaded_arrays: dict[str, np.ndarray[Any, Any]] = {}
            for key, spec in manifest.items():
                if key not in archive.files:
                    raise SerializationError(f"Checkpoint missing array {key!r}.")
                arr = np.asarray(archive[key]).copy()
                if list(arr.shape) != spec["shape"]:
                    raise SerializationError(
                        f"Array {key!r} shape mismatch: "
                        f"got {list(arr.shape)}, expected {spec['shape']}."
                    )
                if arr.dtype.name != spec["dtype"]:
                    raise SerializationError(
                        f"Array {key!r} dtype mismatch: "
                        f"got {arr.dtype.name!r}, expected {spec['dtype']!r}."
                    )
                loaded_arrays[key] = arr
    except SerializationError:
        raise
    except Exception as exc:
        raise SerializationError(f"Failed to load checkpoint arrays: {exc}") from exc

    # Reconstruct model state dict and validate BEFORE mutating model/optimizer.
    model_state: dict[str, np.ndarray[Any, Any]] = {}
    for name in metadata["model_keys"]:
        key = f"model::{name}"
        if key not in loaded_arrays:
            raise SerializationError(f"Missing model array {name!r} in checkpoint.")
        model_state[name] = loaded_arrays[key]

    opt_state: dict[int, dict[str, Any]] = {}
    for idx_str, entry_meta in metadata["optimizer_state_meta"].items():
        restored_entry: dict[str, Any] = {}
        for k, v in entry_meta.items():
            if isinstance(v, dict) and "__array_key__" in v:
                ak = v["__array_key__"]
                if ak not in loaded_arrays:
                    raise SerializationError(f"Missing optimizer array {ak!r}.")
                restored_entry[k] = loaded_arrays[ak]
            else:
                restored_entry[k] = v
        opt_state[int(idx_str)] = restored_entry

    opt_payload = {
        "param_groups": metadata["optimizer_param_groups"],
        "state": opt_state,
    }

    # Validate model & optimizer compatibility first via atomic loaders.
    try:
        model.load_state_dict(model_state, strict=True)
        optimizer.load_state_dict(opt_payload)
        if scheduler is not None and metadata.get("scheduler_state") is not None:
            scheduler.load_state_dict(metadata["scheduler_state"])
        if dataloader is not None and metadata.get("dataloader_state") is not None:
            dataloader.load_state_dict(metadata["dataloader_state"])
        if metadata.get("rng_state") is not None:
            _restore_rng_state(metadata["rng_state"])
    except SerializationError:
        raise
    except Exception as exc:
        raise SerializationError(
            f"Checkpoint incompatible with current objects: {exc}"
        ) from exc

    return {
        "completed_epoch": int(metadata["completed_epoch"]),
        "history": metadata.get("history", {}),
    }
