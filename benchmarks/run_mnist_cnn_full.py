"""Full 54,000-image MNIST CNN training targeting 98%+ official test accuracy.

Validation split (6,000 images) is used for monitoring/selection only.
Official 10,000-image test set is evaluated once after training completes.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np

import tensorix as tx
from tensorix import data, losses, metrics, nn, optim, serialization, training


def _eval_full(model: nn.Module, x: tx.Tensor, y: tx.Tensor) -> dict[str, object]:
    loader = data.DataLoader(data.TensorDataset(x, y), batch_size=256)
    chunks: list[tx.Tensor] = []
    prev = model.training
    try:
        model.eval()
        with tx.no_grad():
            for xb, _ in loader:
                chunks.append(model(xb))
    finally:
        model.train(prev)
    preds = tx.concatenate(chunks, axis=0)
    cm = metrics.confusion_matrix(preds, y, num_classes=10)
    rep = metrics.classification_report(preds, y, num_classes=10)
    return {
        "accuracy": rep["accuracy"],
        "macro_avg": rep["macro_avg"],
        "weighted_avg": rep["weighted_avg"],
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    base = Path("datasets/mnist")
    train_imgs = (
        data.read_idx_images(base / "train-images-idx3-ubyte.gz").astype(np.float32)
        / 255.0
    )
    train_lbls = data.read_idx_labels(base / "train-labels-idx1-ubyte.gz").astype(
        np.int64
    )
    test_imgs = (
        data.read_idx_images(base / "t10k-images-idx3-ubyte.gz").astype(np.float32)
        / 255.0
    )
    test_lbls = data.read_idx_labels(base / "t10k-labels-idx1-ubyte.gz").astype(
        np.int64
    )

    rng = tx.create_generator(42)
    perm = rng.permutation(len(train_imgs))
    tr_idx, val_idx = perm[:54000], perm[54000:]

    x_tr = tx.tensor(train_imgs[tr_idx, np.newaxis, :, :])
    y_tr = tx.tensor(train_lbls[tr_idx])
    x_va = tx.tensor(train_imgs[val_idx, np.newaxis, :, :])
    y_va = tx.tensor(train_lbls[val_idx])
    x_te = tx.tensor(test_imgs[:, np.newaxis, :, :])
    y_te = tx.tensor(test_lbls)

    g = tx.create_generator(42)
    model = nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1, generator=g),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, kernel_size=3, padding=1, generator=g),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 7 * 7, 10, generator=g),
    )
    epochs = 6
    batch_size = 128
    lr = 0.005
    train_loader = data.DataLoader(
        data.TensorDataset(x_tr, y_tr),
        batch_size=batch_size,
        shuffle=True,
        seed=42,
    )
    val_loader = data.DataLoader(data.TensorDataset(x_va, y_va), batch_size=256)
    opt = optim.Adam(model.parameters(), lr=lr)
    sched = optim.CosineAnnealingLR(opt, t_max=epochs)
    trainer = training.Trainer(
        model,
        losses.CrossEntropyLoss(),
        opt,
        scheduler=sched,
        metrics={"acc": metrics.accuracy},
    )

    t0 = time.perf_counter()
    res = trainer.fit(train_loader, epochs=epochs, val_loader=val_loader)
    elapsed_s = time.perf_counter() - t0
    test_eval = _eval_full(model, x_te, y_te)

    with tempfile.TemporaryDirectory() as tmp:
        mdir = Path(tmp) / "mnist_cnn_full"
        serialization.save_model(model, mdir)
        reloaded = serialization.load_model(mdir)
        reloaded.eval()
        model.eval()
        with tx.no_grad():
            p1 = model(x_te[:64]).numpy()
            p2 = reloaded(x_te[:64]).numpy()
        max_diff = float(np.max(np.abs(p1 - p2)))

    out = {
        "params": model.count_parameters(),
        "train_samples": 54000,
        "val_samples": 6000,
        "test_samples": 10000,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": 42,
        "elapsed_s": round(elapsed_s, 2),
        "history": res["history"],
        "test_eval": test_eval,
        "reload_max_diff": max_diff,
    }
    Path("benchmarks/mnist_cnn_full_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(
        f"[cnn_full_54k] params={out['params']:,} | time={elapsed_s:.2f}s | "
        f"val_acc={res['history']['val_acc'][-1] * 100:.2f}% | "
        f"test_acc={float(test_eval['accuracy']) * 100:.2f}% | "
        f"reload_diff={max_diff:.3e}"
    )


if __name__ == "__main__":
    main()
