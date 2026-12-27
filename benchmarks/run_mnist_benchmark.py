"""Real MNIST benchmark training Dense MLP and CNN exclusively on TENSORIX."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np

import tensorix as tx
from tensorix import data, losses, metrics, nn, optim, serialization, training


def _eval_full(
    model: nn.Module, x: tx.Tensor, y: tx.Tensor, batch_size: int = 256
) -> dict[str, object]:
    loader = data.DataLoader(data.TensorDataset(x, y), batch_size=batch_size)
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


def _run_model(
    name: str,
    model: nn.Module,
    x_train: tx.Tensor,
    y_train: tx.Tensor,
    x_val: tx.Tensor,
    y_val: tx.Tensor,
    x_test: tx.Tensor,
    y_test: tx.Tensor,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> dict[str, object]:
    train_loader = data.DataLoader(
        data.TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )
    val_loader = data.DataLoader(data.TensorDataset(x_val, y_val), batch_size=256)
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
    test_eval = _eval_full(model, x_test, y_test)

    # Save and verify restored-model inference parity
    with tempfile.TemporaryDirectory() as tmp:
        mdir = Path(tmp) / name
        serialization.save_model(model, mdir)
        reloaded = serialization.load_model(mdir)
        reloaded.eval()
        model.eval()
        with tx.no_grad():
            p1 = model(x_test[:32]).numpy()
            p2 = reloaded(x_test[:32]).numpy()
        max_diff = float(np.max(np.abs(p1 - p2)))

    out = {
        "name": name,
        "seed": seed,
        "params": model.count_parameters(),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "elapsed_s": round(elapsed_s, 2),
        "history": res["history"],
        "test_eval": test_eval,
        "reload_max_diff": max_diff,
    }
    print(
        f"[{name}] params={out['params']:,} | time={elapsed_s:.2f}s | "
        f"test_acc={float(test_eval['accuracy']) * 100:.2f}% | "
        f"reload_diff={max_diff:.3e}"
    )
    return out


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

    # Train/val split (54,000 train / 6,000 val) + official 10,000 test
    rng = tx.create_generator(42)
    perm = rng.permutation(len(train_imgs))
    tr_idx, val_idx = perm[:54000], perm[54000:]

    x_tr_2d = tx.tensor(train_imgs[tr_idx].reshape(-1, 784))
    y_tr = tx.tensor(train_lbls[tr_idx])
    x_va_2d = tx.tensor(train_imgs[val_idx].reshape(-1, 784))
    y_va = tx.tensor(train_lbls[val_idx])
    x_te_2d = tx.tensor(test_imgs.reshape(-1, 784))
    y_te = tx.tensor(test_lbls)

    dense = nn.Sequential(
        nn.Linear(784, 256, generator=tx.create_generator(42)),
        nn.ReLU(),
        nn.Linear(256, 128, generator=tx.create_generator(43)),
        nn.ReLU(),
        nn.Linear(128, 10, generator=tx.create_generator(44)),
    )
    dense_res = _run_model(
        "dense_mlp",
        dense,
        x_tr_2d,
        y_tr,
        x_va_2d,
        y_va,
        x_te_2d,
        y_te,
        epochs=6,
        batch_size=128,
        lr=0.003,
        seed=42,
    )

    # Compact bounded CNN subset for fast CPU verification
    cnn_n = 12000
    x_tr_4d = tx.tensor(train_imgs[tr_idx[:cnn_n], np.newaxis, :, :])
    y_tr_c = tx.tensor(train_lbls[tr_idx[:cnn_n]])
    x_va_4d = tx.tensor(train_imgs[val_idx[:2000], np.newaxis, :, :])
    y_va_c = tx.tensor(train_lbls[val_idx[:2000]])
    x_te_4d = tx.tensor(test_imgs[:, np.newaxis, :, :])

    cnn_g = tx.create_generator(42)
    cnn = nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1, generator=cnn_g),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, kernel_size=3, padding=1, generator=cnn_g),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 7 * 7, 10, generator=cnn_g),
    )
    cnn_res = _run_model(
        "cnn_convnet",
        cnn,
        x_tr_4d,
        y_tr_c,
        x_va_4d,
        y_va_c,
        x_te_4d,
        y_te,
        epochs=5,
        batch_size=64,
        lr=0.005,
        seed=42,
    )

    out_path = Path("benchmarks/mnist_results.json")
    out_path.write_text(
        json.dumps({"dense": dense_res, "cnn": cnn_res}, indent=2), encoding="utf-8"
    )
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
