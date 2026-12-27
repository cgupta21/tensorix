"""Narrowly scoped, authenticated, bounded lab endpoints for Phase 10 UI tools.

No arbitrary Python execution or filesystem paths are accepted.
"""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

import tensorix as tx
from server.config import ServerConfig
from server.datasets import load_dataset_arrays
from server.security import resolve_safe_child, validate_id
from tensorix import losses, metrics, nn, optim, serialization

__all__ = ["create_lab_router"]


class TensorOpRequest(BaseModel):
    op: Literal[
        "add",
        "sub",
        "mul",
        "div",
        "matmul",
        "exp",
        "log",
        "sqrt",
        "sin",
        "cos",
        "tanh",
        "sum",
        "mean",
        "max",
        "min",
        "transpose",
    ]
    a: list[Any]
    b: list[Any] | None = None
    dtype: Literal["float32", "float64"] = "float32"


class AutogradLabRequest(BaseModel):
    preset: Literal["quadratic", "neuron", "softplus"] = "quadratic"
    x: float = Field(default=2.0, ge=-20.0, le=20.0)
    w: float = Field(default=1.5, ge=-20.0, le=20.0)
    b: float = Field(default=-0.5, ge=-20.0, le=20.0)


class CNNLabRequest(BaseModel):
    pattern: Literal[
        "horizontal_stripes", "vertical_stripes", "checkerboard", "cross"
    ] = "horizontal_stripes"
    seed: int = Field(default=42, ge=0, le=1_000_000)
    out_channels: int = Field(default=4, ge=1, le=8)
    kernel_size: int = Field(default=3, ge=2, le=5)


class OptimizerCompareRequest(BaseModel):
    dataset: Literal["xor", "synthetic_regression"] = "xor"
    steps: int = Field(default=60, ge=5, le=200)
    seed: int = Field(default=42, ge=0, le=1_000_000)


class EvaluateModelRequest(BaseModel):
    model_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    dataset_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]{1,64}$")


def _make_pattern(pattern: str) -> np.ndarray[Any, Any]:
    img = np.zeros((8, 8), dtype=np.float32)
    if pattern == "horizontal_stripes":
        img[::2, :] = 1.0
    elif pattern == "vertical_stripes":
        img[:, ::2] = 1.0
    elif pattern == "checkerboard":
        img[::2, ::2] = 1.0
        img[1::2, 1::2] = 1.0
    else:
        img[3:5, :] = 1.0
        img[:, 3:5] = 1.0
    return img.reshape(1, 1, 8, 8)


def create_lab_router(cfg: ServerConfig, require_auth: Any) -> APIRouter:
    router = APIRouter(prefix="/api/v1/lab", dependencies=[Depends(require_auth)])

    @router.post("/tensor")
    def lab_tensor(payload: TensorOpRequest) -> dict[str, Any]:
        arr_a = np.asarray(payload.a, dtype=payload.dtype)
        if arr_a.size > 4096 or not np.all(np.isfinite(arr_a)):
            raise HTTPException(
                status_code=400, detail="Tensor A must be finite with <= 4096 elements."
            )
        ta = tx.tensor(arr_a, dtype=payload.dtype)
        op = payload.op
        binary_ops = {"add", "sub", "mul", "div", "matmul"}
        if op in binary_ops:
            if payload.b is None:
                raise HTTPException(
                    status_code=400, detail=f"Op {op!r} requires tensor 'b'."
                )
            arr_b = np.asarray(payload.b, dtype=payload.dtype)
            if arr_b.size > 4096 or not np.all(np.isfinite(arr_b)):
                raise HTTPException(
                    status_code=400,
                    detail="Tensor B must be finite with <= 4096 elements.",
                )
            tb = tx.tensor(arr_b, dtype=payload.dtype)
            if op == "add":
                out = ta + tb
            elif op == "sub":
                out = ta - tb
            elif op == "mul":
                out = ta * tb
            elif op == "div":
                out = ta / tb
            else:
                out = ta @ tb
        elif op == "exp":
            out = ta.exp()
        elif op == "log":
            out = ta.log()
        elif op == "sqrt":
            out = ta.sqrt()
        elif op == "sin":
            out = ta.sin()
        elif op == "cos":
            out = ta.cos()
        elif op == "tanh":
            out = ta.tanh()
        elif op == "sum":
            out = ta.sum()
        elif op == "mean":
            out = ta.mean()
        elif op == "max":
            out = ta.max()
        elif op == "min":
            out = ta.min()
        else:
            out = ta.transpose()
        return {
            "op": op,
            "shape": list(out.shape),
            "dtype": out.dtype.name,
            "strides": list(out.strides),
            "size": out.size,
            "result": out.tolist(),
        }

    @router.post("/autograd")
    def lab_autograd(payload: AutogradLabRequest) -> dict[str, Any]:
        x = tx.tensor(payload.x, dtype=tx.FLOAT64, requires_grad=True)
        w = tx.tensor(payload.w, dtype=tx.FLOAT64, requires_grad=True)
        b = tx.tensor(payload.b, dtype=tx.FLOAT64, requires_grad=True)

        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, str]] = []

        if payload.preset == "quadratic":
            t1 = x * x
            t2 = w * x
            t3 = t1 + t2
            out = t3 + b
            out.backward()
            nodes = [
                {
                    "id": "x",
                    "label": "x (leaf)",
                    "value": x.item(),
                    "grad": x.grad.item() if x.grad is not None else 0.0,
                },
                {
                    "id": "w",
                    "label": "w (leaf)",
                    "value": w.item(),
                    "grad": w.grad.item() if w.grad is not None else 0.0,
                },
                {
                    "id": "b",
                    "label": "b (leaf)",
                    "value": b.item(),
                    "grad": b.grad.item() if b.grad is not None else 0.0,
                },
                {"id": "t1", "label": "x * x", "value": t1.item(), "grad": 1.0},
                {"id": "t2", "label": "w * x", "value": t2.item(), "grad": 1.0},
                {"id": "t3", "label": "t1 + t2", "value": t3.item(), "grad": 1.0},
                {"id": "out", "label": "y = t3 + b", "value": out.item(), "grad": 1.0},
            ]
            edges = [
                {"source": "x", "target": "t1"},
                {"source": "w", "target": "t2"},
                {"source": "x", "target": "t2"},
                {"source": "t1", "target": "t3"},
                {"source": "t2", "target": "t3"},
                {"source": "t3", "target": "out"},
                {"source": "b", "target": "out"},
            ]
        elif payload.preset == "neuron":
            z = w * x + b
            out = z.tanh()
            out.backward()
            dz = 1.0 - float(out.item()) ** 2
            nodes = [
                {
                    "id": "x",
                    "label": "x (leaf)",
                    "value": x.item(),
                    "grad": x.grad.item() if x.grad is not None else 0.0,
                },
                {
                    "id": "w",
                    "label": "w (leaf)",
                    "value": w.item(),
                    "grad": w.grad.item() if w.grad is not None else 0.0,
                },
                {
                    "id": "b",
                    "label": "b (leaf)",
                    "value": b.item(),
                    "grad": b.grad.item() if b.grad is not None else 0.0,
                },
                {"id": "z", "label": "w*x + b", "value": z.item(), "grad": dz},
                {"id": "out", "label": "tanh(z)", "value": out.item(), "grad": 1.0},
            ]
            edges = [
                {"source": "x", "target": "z"},
                {"source": "w", "target": "z"},
                {"source": "b", "target": "z"},
                {"source": "z", "target": "out"},
            ]
        else:
            e = x.exp()
            s = e + 1.0
            out = s.log()
            out.backward()
            nodes = [
                {
                    "id": "x",
                    "label": "x (leaf)",
                    "value": x.item(),
                    "grad": x.grad.item() if x.grad is not None else 0.0,
                },
                {
                    "id": "e",
                    "label": "exp(x)",
                    "value": e.item(),
                    "grad": 1.0 / float(s.item()),
                },
                {
                    "id": "s",
                    "label": "exp(x) + 1",
                    "value": s.item(),
                    "grad": 1.0 / float(s.item()),
                },
                {
                    "id": "out",
                    "label": "log(s)",
                    "value": out.item(),
                    "grad": 1.0,
                },
            ]
            edges = [
                {"source": "x", "target": "e"},
                {"source": "e", "target": "s"},
                {"source": "s", "target": "out"},
            ]
        return {"preset": payload.preset, "nodes": nodes, "edges": edges}

    @router.post("/cnn")
    def lab_cnn(payload: CNNLabRequest) -> dict[str, Any]:
        rng = tx.create_generator(payload.seed)
        img_arr = _make_pattern(payload.pattern)
        x = tx.tensor(img_arr)
        conv = nn.Conv2d(
            1,
            payload.out_channels,
            kernel_size=payload.kernel_size,
            padding=payload.kernel_size // 2,
            generator=rng,
        )
        model = nn.Sequential(conv, nn.ReLU(), nn.MaxPool2d(2))
        fmaps = nn.capture_feature_maps(model, x, max_samples=1)
        kernels = nn.inspect_kernels(conv)
        return {
            "pattern": payload.pattern,
            "input": img_arr[0, 0].tolist(),
            "kernel_shape": list(kernels["shape"]),
            "kernels": kernels["data"][:, 0].tolist(),
            "feature_maps": [
                {
                    "layer": fm["layer"],
                    "shape": list(fm["shape"]),
                    "data": fm["data"][0].tolist(),
                }
                for fm in fmaps
            ],
        }

    @router.post("/optimizer-compare")
    def lab_optimizer_compare(payload: OptimizerCompareRequest) -> dict[str, Any]:
        if payload.dataset == "xor":
            x = tx.tensor(
                [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=tx.FLOAT64
            )
            y = tx.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=tx.FLOAT64)
            in_dim = 2
        else:
            x_np, y_np, _ = load_dataset_arrays(cfg, "synthetic_regression")
            x = tx.tensor(x_np, dtype=tx.FLOAT64)
            y = tx.tensor(y_np, dtype=tx.FLOAT64)
            in_dim = 3

        criterion = losses.MSELoss()
        specs: list[tuple[str, Any]] = [
            ("SGD (mu=0.9)", lambda p: optim.SGD(p, lr=0.15, momentum=0.9)),
            ("Adam", lambda p: optim.Adam(p, lr=0.05)),
            ("AdamW", lambda p: optim.AdamW(p, lr=0.05, weight_decay=0.01)),
            ("RMSprop", lambda p: optim.RMSprop(p, lr=0.02)),
            ("Adagrad", lambda p: optim.Adagrad(p, lr=0.15)),
        ]
        results: list[dict[str, Any]] = []
        for name, opt_fn in specs:
            g = tx.create_generator(payload.seed)
            model = nn.Sequential(
                nn.Linear(in_dim, 8, dtype=tx.FLOAT64, generator=g),
                nn.Tanh(),
                nn.Linear(8, 1, dtype=tx.FLOAT64, generator=g),
            )
            opt = opt_fn(model.parameters())
            curve: list[float] = []
            t0 = time.perf_counter()
            for _ in range(payload.steps):
                loss = criterion(model(x), y)
                curve.append(round(float(loss.item()), 6))
                opt.zero_grad()
                loss.backward()
                opt.step()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            results.append(
                {
                    "optimizer": name,
                    "losses": curve,
                    "final_loss": curve[-1],
                    "elapsed_ms": round(elapsed_ms, 2),
                }
            )
        return {
            "dataset": payload.dataset,
            "steps": payload.steps,
            "results": results,
        }

    @router.post("/evaluate")
    def lab_evaluate(payload: EvaluateModelRequest) -> dict[str, Any]:
        safe_mid = validate_id(payload.model_id, label="model_id")
        safe_did = validate_id(payload.dataset_id, label="dataset_id")
        model_dir = resolve_safe_child(cfg.models_dir, safe_mid, label="model_id")
        model = serialization.load_model(model_dir, max_bytes=cfg.max_artifact_bytes)
        model.eval()
        x_arr, y_arr, ds_meta = load_dataset_arrays(cfg, safe_did)
        with tx.no_grad():
            preds = model(tx.tensor(x_arr))
        targets = tx.tensor(y_arr)
        task = ds_meta.get("task_type", "regression")
        if task in ("binary_classification", "multiclass"):
            cm = metrics.confusion_matrix(preds, targets)
            report = metrics.classification_report(preds, targets)
            return {
                "task_type": task,
                "confusion_matrix": cm.tolist(),
                "report": report,
                "predictions": preds.tolist()[:20],
                "targets": y_arr.tolist()[:20],
            }
        return {
            "task_type": "regression",
            "mse": metrics.mse(preds, targets),
            "mae": metrics.mae(preds, targets),
            "rmse": metrics.rmse(preds, targets),
            "r2": metrics.r2_score(preds, targets),
            "predictions": preds.tolist()[:20],
            "targets": y_arr.tolist()[:20],
        }

    return router
