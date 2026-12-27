"""Learn XOR with formal TENSORIX MSELoss and Adam optimizer (Phase 05)."""

from __future__ import annotations

import numpy as np

import tensorix as tx
from tensorix import losses, nn, optim


def main() -> None:
    seed = 42
    lr = 0.05
    steps = 400
    rng = tx.create_generator(seed)

    x = tx.tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=tx.FLOAT64,
    )
    y = tx.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=tx.FLOAT64)

    model = nn.Sequential(
        nn.Linear(2, 8, dtype=tx.FLOAT64, generator=rng),
        nn.Tanh(),
        nn.Linear(8, 1, dtype=tx.FLOAT64, generator=rng),
        nn.Sigmoid(),
    )
    criterion = losses.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    initial_loss = 0.0
    final_loss = 0.0
    for step in range(steps):
        pred = model(x)
        loss = criterion(pred, y)
        if step == 0:
            initial_loss = float(loss.item())
        final_loss = float(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    preds = model(x).numpy().ravel()
    binary = (preds >= 0.5).astype(np.float64)
    acc = float(np.mean(binary == y.numpy().ravel()))

    print("=== TENSORIX XOR Network (Phase 05) ===")
    print(f"Seed:         {seed}")
    print("Architecture: Linear(2, 8) -> Tanh -> Linear(8, 1) -> Sigmoid")
    print("Loss/Optim:   MSELoss + Adam(lr=0.05)")
    print(f"Iterations:   {steps}")
    print(f"Initial loss: {initial_loss:.6f}")
    print(f"Final loss:   {final_loss:.6f}")
    print(f"Predictions:  {np.round(preds, 4).tolist()}")
    print(f"Accuracy:     {acc * 100.0:.1f}%")


if __name__ == "__main__":
    main()
