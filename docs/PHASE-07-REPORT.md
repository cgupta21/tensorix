# TENSORIX Phase 07 Report — Convolutional Neural Networks

**Date:** 2026-12-27  
**Workspace:** `C:\CG_PROJECT\TENSORIX`  
**Package Version:** `0.7.0.dev0`  
**Git Branch:** `main` (no commits, no remote)

---

## 1. Implemented APIs (`tensorix/nn/`)

- **Convolution (`conv.py`):** `Conv2d`, `conv2d` — NCHW layout, configurable channels, rectangular `kernel_size`, `stride`, zero-`padding`, optional `bias`, deterministic Kaiming uniform initialization. Uses vectorized `sliding_window_view` `im2col` / `col2im` chunked by `memory_budget_bytes` (default `64 MiB`). Explicitly rejects `groups != 1` and `dilation != 1` with `ConfigurationError`.
- **Pooling (`pool.py`):** `MaxPool2d`/`max_pool2d`, `AvgPool2d`/`avg_pool2d`, `AdaptiveAvgPool2d`/`adaptive_avg_pool2d`.
  - `MaxPool2d`: pads with `-inf`, uses deterministic **first-occurrence row-major** tie-breaking.
  - `AvgPool2d`: documented **`count_include_pad=True`** semantics (divides by full window area `K_h * K_w`).
  - `AdaptiveAvgPool2d`: standard floor/ceil window bounds (`floor(i*H/H_out)` to `ceil((i+1)*H/H_out)`).
  - All backward rules accumulate gradients cleanly across overlapping windows.
- **Vision & Inspection (`vision.py`):** `to_nchw`, `normalize_images`, `inspect_kernels`, `capture_feature_maps` (defensive copies under `eval()` + `no_grad()`).

All APIs are exported via `tensorix.nn`.

---

## 2. Numerical Verification & Test Results

- `tests/unit/test_cnn.py`: independent naive nested-loop `Conv2d` reference parity (multiple channels, rectangular kernels, stride, padding, bias), `float64` finite-difference `gradcheck` for input/weight/bias (including forced multi-chunk `memory_budget_bytes=64`), pooling forward/backward (overlapping windows & deterministic ties), unsupported config rejection, and vision inspection mutation safety.
- `tests/integration/test_cnn_training.py`: end-to-end synthetic stripe CNN training with unequal batch sizes + `accumulation_steps=2` and checkpoint round-trip preserving exact predictions.

---

## 3. Examples

- `examples/cnn_basics.py`: prints model summary (`363` params), feature map shapes, and `Conv0` kernel bounds.
- `examples/synthetic_image_classifier.py`: train loss `0.6197 -> 0.0001`, val loss `0.0001`, val accuracy **`100.0%`**.
- `examples/mnist_cnn.py`: **PENDING** — local IDX files not present under `datasets/mnist/` (no automatic download performed).

---

## 4. Benchmarks (`benchmarks/bench_cnn.py`)

- Hardware: `AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD` (`Windows-11-10.0.26300-SP0`)
- Software: Python `3.13.17`, NumPy `2.5.5`, TENSORIX `0.7.0.dev0`, `dtype=float32`, `reps=20`

| Benchmark | Config | Result |
| --- | --- | ---: |
| `Conv2d(3->8, k=3, p=1)` fwd | `(16, 3, 28, 28)` | `0.716 ms` |
| `Conv2d(3->8, k=3, p=1)` bwd | `(16, 3, 28, 28)` | `1.701 ms` |
| `Conv2d` single-chunk `im2col` est. | `(16, 3, 28, 28)` | `1323.0 KiB` |
| `MaxPool2d(2)` fwd | `(16, 3, 28, 28)` | `0.432 ms` |
| `MaxPool2d(2)` bwd | `(16, 3, 28, 28)` | `0.158 ms` |
| Training throughput | `64 imgs, 1x16x16, 5 epochs` | `15,252.0 imgs/s` (`0.021 s`) |

---

## 5. Known Limitations & Deferred Work

- CPU-only (`device="cpu"`), NumPy as sole runtime dependency.
- Grouped and dilated convolutions are not supported.
- MNIST held-out evaluation is pending manual placement of IDX files under `datasets/mnist/`.
- Dropout, BatchNorm, EarlyStopping, backend API, and frontend remain deferred.
- No remote repository, commit, or push created.
