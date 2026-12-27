"""Built-in synthetic datasets and bounded local numeric dataset storage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from server.config import ServerConfig
from server.security import resolve_safe_child
from tensorix.exceptions import ConfigurationError, ShapeError

__all__ = [
    "BUILTIN_DATASETS",
    "import_numeric_dataset",
    "list_datasets",
    "load_dataset_arrays",
]

BUILTIN_DATASETS: dict[str, dict[str, Any]] = {
    "xor": {
        "id": "xor",
        "name": "XOR Logic Gate",
        "task_type": "binary_classification",
        "num_samples": 4,
        "feature_shape": [2],
        "num_classes": 2,
        "builtin": True,
    },
    "synthetic_regression": {
        "id": "synthetic_regression",
        "name": "Synthetic Linear Regression",
        "task_type": "regression",
        "num_samples": 120,
        "feature_shape": [3],
        "num_classes": None,
        "builtin": True,
    },
    "synthetic_multiclass": {
        "id": "synthetic_multiclass",
        "name": "Synthetic 3-Class Blobs",
        "task_type": "multiclass",
        "num_samples": 120,
        "feature_shape": [2],
        "num_classes": 3,
        "builtin": True,
    },
    "synthetic_stripes": {
        "id": "synthetic_stripes",
        "name": "Synthetic 8x8 Stripes (NCHW)",
        "task_type": "multiclass",
        "num_samples": 80,
        "feature_shape": [1, 8, 8],
        "num_classes": 2,
        "builtin": True,
    },
}


def list_datasets(config: ServerConfig) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = list(BUILTIN_DATASETS.values())
    if config.datasets_dir.is_dir():
        for entry in sorted(config.datasets_dir.iterdir()):
            meta_file = entry / "meta.json"
            if entry.is_dir() and meta_file.is_file():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                items.append(meta)
    return items


def import_numeric_dataset(
    config: ServerConfig,
    *,
    dataset_id: str,
    name: str,
    task_type: str,
    features: list[list[float]],
    targets: list[Any],
) -> dict[str, Any]:
    if dataset_id in BUILTIN_DATASETS:
        raise ConfigurationError(f"Cannot overwrite built-in dataset {dataset_id!r}.")
    if len(features) != len(targets):
        raise ShapeError(
            f"Feature count ({len(features)}) != target count ({len(targets)})."
        )
    if len(features) > config.max_dataset_rows:
        raise ConfigurationError(
            f"Dataset exceeds max_dataset_rows ({config.max_dataset_rows})."
        )
    x_arr = np.asarray(features, dtype=np.float32)
    if x_arr.ndim < 2 or not np.all(np.isfinite(x_arr)):
        raise ConfigurationError("Features must be finite rectangular numeric rows.")
    if x_arr.shape[1] > config.max_dataset_features:
        raise ConfigurationError(
            f"Feature dim ({x_arr.shape[1]}) exceeds limit "
            f"({config.max_dataset_features})."
        )

    if task_type == "multiclass":
        y_arr = np.asarray(targets, dtype=np.int64)
        num_classes: int | None = int(np.max(y_arr)) + 1
    else:
        y_arr = np.asarray(targets, dtype=np.float32)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 1)
        num_classes = 2 if task_type == "binary_classification" else None

    target_dir = resolve_safe_child(config.datasets_dir, dataset_id, label="dataset_id")
    target_dir.mkdir(parents=True, exist_ok=True)
    savez_fn: Any = np.savez
    savez_fn(target_dir / "data.npz", x=x_arr, y=y_arr)
    meta = {
        "id": dataset_id,
        "name": name,
        "task_type": task_type,
        "num_samples": int(x_arr.shape[0]),
        "feature_shape": [int(d) for d in x_arr.shape[1:]],
        "num_classes": num_classes,
        "builtin": False,
    }
    (target_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_dataset_arrays(
    config: ServerConfig,
    dataset_id: str,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], dict[str, Any]]:
    if dataset_id == "xor":
        x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
        y = np.array([[0], [1], [1], [0]], dtype=np.float32)
        return x, y, BUILTIN_DATASETS["xor"]

    if dataset_id == "synthetic_regression":
        rng = np.random.default_rng(10)
        x = rng.standard_normal((120, 3), dtype=np.float32)
        w = np.array([[2.0], [-1.5], [0.8]], dtype=np.float32)
        y = x @ w + 0.5
        return x, y, BUILTIN_DATASETS["synthetic_regression"]

    if dataset_id == "synthetic_multiclass":
        rng = np.random.default_rng(7)
        centers = np.array([[2.0, 0.0], [-1.0, 2.0], [-1.0, -2.0]], dtype=np.float32)
        xs = [
            c + 0.45 * rng.standard_normal((40, 2)).astype(np.float32) for c in centers
        ]
        ys = [np.full(40, i, dtype=np.int64) for i in range(3)]
        return (
            np.concatenate(xs, axis=0),
            np.concatenate(ys, axis=0),
            BUILTIN_DATASETS["synthetic_multiclass"],
        )

    if dataset_id == "synthetic_stripes":
        rng = np.random.default_rng(42)
        xs_list: list[np.ndarray[Any, Any]] = []
        ys_list: list[int] = []
        for _ in range(40):
            h_img = np.zeros((1, 8, 8), dtype=np.float32)
            h_img[0, ::2, :] = 1.0
            h_img += 0.05 * rng.standard_normal((1, 8, 8)).astype(np.float32)
            xs_list.append(h_img)
            ys_list.append(0)
            v_img = np.zeros((1, 8, 8), dtype=np.float32)
            v_img[0, :, ::2] = 1.0
            v_img += 0.05 * rng.standard_normal((1, 8, 8)).astype(np.float32)
            xs_list.append(v_img)
            ys_list.append(1)
        return (
            np.stack(xs_list, axis=0),
            np.array(ys_list, dtype=np.int64),
            BUILTIN_DATASETS["synthetic_stripes"],
        )

    ds_dir: Path = resolve_safe_child(
        config.datasets_dir, dataset_id, label="dataset_id"
    )
    meta_file = ds_dir / "meta.json"
    npz_file = ds_dir / "data.npz"
    if not meta_file.is_file() or not npz_file.is_file():
        raise ConfigurationError(f"Dataset {dataset_id!r} not found.")
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    with np.load(npz_file, allow_pickle=False) as archive:
        return np.asarray(archive["x"]).copy(), np.asarray(archive["y"]).copy(), meta
