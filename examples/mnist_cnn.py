"""MNIST CNN training using local IDX files only (no auto-download)."""

from __future__ import annotations

from pathlib import Path

import tensorix as tx
from tensorix import data, losses, metrics, nn, optim, training


def main() -> None:
    base = Path("datasets/mnist")
    train_images = base / "train-images-idx3-ubyte.gz"
    train_labels = base / "train-labels-idx1-ubyte.gz"
    test_images = base / "t10k-images-idx3-ubyte.gz"
    test_labels = base / "t10k-labels-idx1-ubyte.gz"

    if not all(
        p.is_file() for p in (train_images, train_labels, test_images, test_labels)
    ):
        print("MNIST local IDX files not found under datasets/mnist/.")
        print("Status: PENDING (no automatic download performed).")
        print("Place IDX files manually from a trusted mirror to run evaluation.")
        return

    train_ds = data.MNISTLocalDataset(train_images, train_labels, normalize=True)
    test_ds = data.MNISTLocalDataset(test_images, test_labels, normalize=True)
    train_loader = data.DataLoader(train_ds, batch_size=64, shuffle=True, seed=42)
    test_loader = data.DataLoader(test_ds, batch_size=128)

    rng = tx.create_generator(42)
    model = nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1, generator=rng),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, kernel_size=3, padding=1, generator=rng),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 10, generator=rng),
    )
    opt = optim.Adam(model.parameters(), lr=0.005)
    trainer = training.Trainer(
        model,
        losses.CrossEntropyLoss(),
        opt,
        metrics={"acc": metrics.accuracy},
    )
    trainer.fit(train_loader, epochs=3, val_loader=test_loader)
    stats = trainer.evaluate(test_loader)
    print(f"MNIST test loss={stats['loss']:.4f}, acc={stats['acc'] * 100.0:.2f}%")


if __name__ == "__main__":
    main()
