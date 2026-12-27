# TENSORIX Phase 08 Report — Regularization & Evaluation

**Date:** 2026-12-27  
**Workspace:** `C:\CG_PROJECT\TENSORIX`  
**Package Version:** `0.8.0.dev0`  
**Git Branch:** `main` (no commits, no remote)

---

## 1. Implemented APIs

- **Persistent buffers (`tensorix/nn/module.py`):** `register_buffer()`, `buffers()`, `named_buffers()`, integrated atomically into `state_dict()` and `load_state_dict()`.
- **Regularization (`tensorix/nn/regularization.py`):** `Dropout`, `Dropout2d` (inverted scaling in train, identity in eval, deterministic RNG), `l1_penalty`, `l2_penalty` (shared-param deduplication).
- **Normalization (`tensorix/nn/normalization.py`):** `BatchNorm1d`, `BatchNorm2d` (running stats buffers, unbiased `running_var`, explicit `count < 2` rejection during training), `LayerNorm`.
- **Early Stopping (`tensorix/training/callbacks.py`):** `EarlyStopping` callback with `monitor`, `mode`, `patience`, `min_delta`, and defensive `restore_best_weights` (explicitly documented as restoring model weights/buffers only, not rolling back optimizer/scheduler epoch state).
- **Evaluation Metrics (`tensorix/metrics/`):** `accuracy`, `confusion_matrix`, `precision_recall_f1` (`binary`, `micro`, `macro`, `weighted`), `precision_score`, `recall_score`, `f1_score`, `classification_report`, `mse`, `mae`, `rmse`, `r2_score` — all computed from aggregated sufficient statistics.
- **Safe Model Serialization (`tensorix/serialization/model_io.py`):** `save_model` / `load_model` using versioned JSON metadata + `weights.npz` (`allow_pickle=False`), explicit built-in layer allowlist (rejects custom `Module` subclasses), size cap, atomic `os.replace`. No `pickle`, `eval`, or dynamic imports.

---

## 2. Examples & Results

- **`examples/regularization_comparison.py`** (identical seeded split):
  - `Unregularized`: `epochs=30`, `val_loss=0.3869`, `val_r2=0.9491`
  - `BN+Drop+AdamW`: `epochs=28`, `val_loss=0.3711`, `val_r2=0.9512`
- **`examples/model_evaluation.py`:** confusion matrix, `83.3%` accuracy, macro/weighted averages, and regression metrics (`MSE=0.0250`, `MAE=0.1500`, `RMSE=0.1581`, `R2=0.9840`).
- **`examples/model_save_load.py`:** `max_diff=0.000e+00` after saving & reloading `Linear -> LayerNorm -> GELU -> Linear`.
- **MNIST held-out evaluation:** remains **PENDING** (local IDX files not present under `datasets/mnist/`; no auto-download).

---

## 3. Benchmarks (`benchmarks/bench_regularization.py`)

`AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD`, `Windows-11-10.0.26300-SP0`, Python `3.13.17`, NumPy `2.5.5`, `dtype=float32`, `reps=30`:

| Layer | Forward (ms) | Backward (ms) |
| --- | ---: | ---: |
| `Dropout(0.5) (64,256)` | `0.0756` | `0.1133` |
| `BatchNorm1d(256)` | `0.0823` | `0.0829` |
| `LayerNorm(256)` | `0.0588` | `0.0831` |
| `BatchNorm2d(16)` | `0.3413` | `0.4580` |
| `Dropout2d(0.5) (16,16,16,16)` | `0.0897` | `0.2242` |

---

## 4. Known Limitations & Deferred Work

- CPU-only (`device="cpu"`), NumPy as sole runtime dependency.
- `save_model`/`load_model` supports built-in registered layers and `Sequential` only.
- MNIST real-dataset evaluation remains pending manual local IDX placement.
- Backend API and frontend remain deferred.
- No remote repository, commit, or push created.
