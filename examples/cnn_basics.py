"""Basic CNN usage, kernel inspection, and feature-map capture (Phase 07)."""

from __future__ import annotations

import tensorix as tx
from tensorix import nn


def main() -> None:
    rng = tx.create_generator(42)
    model = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1, generator=rng),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(4, 8, kernel_size=3, padding=1, generator=rng),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 3, generator=rng),
    )
    print(model)
    print(f"Total parameters: {model.count_parameters()}")

    x = tx.randn(2, 1, 8, 8, generator=rng)
    fmaps = nn.capture_feature_maps(model, x, max_samples=1)
    print("\nFeature maps:")
    for fm in fmaps:
        print(f"  {fm['layer']:<28} shape={fm['shape']}")

    conv0 = model[0]
    assert isinstance(conv0, nn.Conv2d)
    info = nn.inspect_kernels(conv0)
    print(
        f"\nConv0 kernels: shape={info['shape']}, "
        f"min={info['min']:.4f}, max={info['max']:.4f}"
    )


if __name__ == "__main__":
    main()
