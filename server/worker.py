"""Isolated training subprocess worker (Windows & Linux spawn-safe).

Reads job configuration JSON, emits structured JSON-line telemetry to stdout,
watches for a cooperative cancel marker file, runs real TENSORIX Trainer, and
saves the trained built-in model atomically with allow_pickle=False.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import tensorix as tx
from server.config import ServerConfig
from server.datasets import load_dataset_arrays
from server.model_builder import build_model_from_spec
from tensorix import data, losses, metrics, optim, serialization, training


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _make_loss(name: str) -> Any:
    if name == "mse":
        return losses.MSELoss()
    if name == "l1":
        return losses.L1Loss()
    if name == "bce_with_logits":
        return losses.BCEWithLogitsLoss()
    return losses.CrossEntropyLoss()


def _make_optimizer(
    name: str, params: Any, lr: float, weight_decay: float
) -> optim.Optimizer:
    if name == "sgd":
        return optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "adamw":
        return optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "rmsprop":
        return optim.RMSprop(params, lr=lr, weight_decay=weight_decay)
    if name == "adagrad":
        return optim.Adagrad(params, lr=lr, weight_decay=weight_decay)
    return optim.Adam(params, lr=lr, weight_decay=weight_decay)


def main(job_spec_path: str) -> int:
    spec = json.loads(Path(job_spec_path).read_text(encoding="utf-8"))
    cfg = ServerConfig(storage_dir=Path(spec["storage_dir"]))
    cancel_file = Path(spec["cancel_file"])
    hp = spec["hyperparams"]
    seed = int(hp.get("seed", 42))
    tx.set_seed(seed)

    x_arr, y_arr, ds_meta = load_dataset_arrays(cfg, spec["dataset_id"])
    full_ds = data.TensorDataset(tx.tensor(x_arr), tx.tensor(y_arr))
    n_total = len(full_ds)
    val_split = float(hp.get("val_split", 0.0))
    val_loader: data.DataLoader | None = None
    if val_split > 0.0 and n_total >= 5:
        n_val = max(1, round(n_total * val_split))
        n_train = n_total - n_val
        train_ds, val_ds = data.random_split(
            full_ds, [n_train, n_val], generator=tx.create_generator(seed)
        )
        val_loader = data.DataLoader(val_ds, batch_size=int(hp["batch_size"]))
    else:
        train_ds = full_ds  # type: ignore[assignment]

    train_loader = data.DataLoader(
        train_ds,
        batch_size=int(hp["batch_size"]),
        shuffle=True,
        seed=seed,
    )

    model = build_model_from_spec(spec["architecture"], seed=seed)
    loss_fn = _make_loss(str(hp.get("loss", "mse")))
    optimizer = _make_optimizer(
        str(hp.get("optimizer", "adam")),
        model.parameters(),
        float(hp["learning_rate"]),
        float(hp.get("weight_decay", 0.0)),
    )
    sched_name = str(hp.get("scheduler", "none"))
    scheduler: optim.LRScheduler | None = None
    if sched_name == "step":
        scheduler = optim.StepLR(
            optimizer, step_size=max(1, int(hp["epochs"]) // 3), gamma=0.5
        )
    elif sched_name == "cosine":
        scheduler = optim.CosineAnnealingLR(optimizer, t_max=int(hp["epochs"]))

    task_type = ds_meta.get("task_type", "regression")
    metric_fns: dict[str, Any] = {}
    if task_type in ("binary_classification", "multiclass"):
        metric_fns["acc"] = metrics.accuracy
    else:
        metric_fns["mae"] = metrics.mae

    class StreamCallback(training.Callback):
        def __init__(self, tr: training.Trainer) -> None:
            self.tr = tr

        def on_batch_end(self, event: training.TrainingEvent) -> None:
            if cancel_file.exists():
                self.tr.request_cancel()

        def on_epoch_end(self, event: training.TrainingEvent) -> None:
            _emit(event.to_dict())
            if cancel_file.exists():
                self.tr.request_cancel()

    trainer = training.Trainer(
        model,
        loss_fn,
        optimizer,
        scheduler=scheduler,
        metrics=metric_fns,
        max_grad_norm=hp.get("max_grad_norm"),
    )
    trainer.callbacks.append(StreamCallback(trainer))
    result = trainer.fit(train_loader, epochs=int(hp["epochs"]), val_loader=val_loader)

    if result["cancelled"]:
        _emit({"event_type": "cancelled", "epoch": result["completed_epoch"]})
        return 0

    eval_loader = val_loader if val_loader is not None else train_loader
    eval_stats = trainer.evaluate(eval_loader)
    model_dir = Path(spec["model_dir"])
    serialization.save_model(model, model_dir)
    _emit(
        {
            "event_type": "completed",
            "epoch": result["completed_epoch"],
            "param_count": model.count_parameters(),
            "eval_metrics": eval_stats,
        }
    )
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(2)
    try:
        sys.exit(main(sys.argv[1]))
    except Exception as exc:
        _emit({"event_type": "error", "detail": str(exc)})
        sys.exit(1)
