# TENSORIX Phase 05 Report — Loss Functions & Optimizers

**Date:** 2026-12-27  
**Workspace:** `C:\CG_PROJECT\TENSORIX`  
**Package Version:** `0.5.0.dev0`  
**Git Branch:** `main` (no commits, no remote)

---

## 1. Loss Functions (`tensorix/losses/`)

Implemented both functional (`tensorix.losses.functional`) and module (`tensorix.losses.*`) APIs supporting `none`, `mean`, and `sum` reductions:

| Loss | Formula / Numerical Stability | Key Conventions |
| --- | --- | --- |
| `MSELoss` | $(y - \hat{y})^2$ | Empty `sum`=`0.0`, `mean`=`nan` (warning preserved) |
| `L1Loss` | $|y - \hat{y}|$ | Subgradient `0` at $y = \hat{y}$ |
| `HuberLoss` | $0.5 d^2$ if $|d| \le \delta$, else $\delta(|d| - 0.5\delta)$ | Requires $\delta > 0$ |
| `BCELoss` | $-[y \log p + (1-y)\log(1-p)]$ | Validates finite $p \in [0, 1]$ (`NumericalError`); internal `eps` clamp |
| `BCEWithLogitsLoss` | $\max(x, 0) - x y + \log(1 + e^{-|x|})$ | Overflow-safe backward $\sigma(x) - y$ |
| `NLLLoss` | $-\log p[y]$ | 1-D `(C,)` or 2-D `(N, C)` input; integer labels validated in `[0, C)` |
| `CrossEntropyLoss` | `nll_loss(log_softmax(logits, -1), target)` | Stable for extreme logits ($\pm 1000$) |

---

## 2. Optimizers & Gradient Utilities (`tensorix/optim/`)

- **`Optimizer` base class (`base.py`):** parameter groups with per-group overrides, duplicate parameter rejection, leaf/float validation, `zero_grad(set_to_none=True)`, defensively copied `state_dict()`, and atomic `load_state_dict()`.
- **`SGD`:** coupled L2 weight decay, optional momentum (`buf = g` on step 1, else `mu * buf + g`), and Nesterov (`g + mu * buf`).
- **`Adam`:** coupled L2 weight decay, bias-corrected first/second moments, `eps` outside `sqrt`.
- **`AdamW`:** **decoupled** weight decay `p *= (1 - lr * wd)` applied directly to parameter before adaptive step.
- **`RMSprop`:** running squared-gradient average with optional momentum and coupled L2 weight decay.
- **`Adagrad`:** cumulative squared-gradient scaling with coupled L2 weight decay.
- **Gradient clipping (`clip_grad.py`):** `clip_grad_norm_()` (global norm, shared-param deduplication, `error_if_nonfinite`) and `clip_grad_value_()`.

All optimizer steps execute inside `no_grad()` and update parameters through `Parameter.set_data()`, preserving `id(param)` and `dtype` without corrupting retained backward graphs.

---

## 3. Examples & Optimizer Comparison

### Formal XOR (`examples/xor_network.py`)
- `Linear(2,8) -> Tanh -> Linear(8,1) -> Sigmoid`, `MSELoss`, `Adam(lr=0.05)`, `400` steps, `seed=42`.
- Loss: `0.250765 -> 0.000034`; Predictions: `[0.0062, 0.9959, 0.9928, 0.0051]`; Accuracy: **`100.0%`**.

### Optimizer Comparison (`examples/optimizer_comparison.py`)
Identical initialization (`seed=42`), dataset, `steps=300`, `dtype=float64`:

| Optimizer | Init | @100 | @200 | Final | Acc | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `SGD (mu=0.9)` | `0.2508` | `0.0072` | `0.0016` | `0.0009` | `100.0%` | `79.60` |
| `Adam` | `0.2508` | `0.0002` | `0.0001` | `0.0001` | `100.0%` | `78.94` |
| `AdamW` | `0.2508` | `0.0003` | `0.0002` | `0.0001` | `100.0%` | `72.40` |
| `RMSprop` | `0.2508` | `0.0022` | `0.0006` | `0.0003` | `100.0%` | `61.41` |
| `Adagrad` | `0.2508` | `0.0030` | `0.0012` | `0.0007` | `100.0%` | `61.51` |

---

## 4. Optimizer Step Benchmarks (`benchmarks/bench_optimizers.py`)

`AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD`, `Windows-11-10.0.26300-SP0`, Python `3.13.17`, NumPy `2.5.5`, `shape=(512, 512)`, `dtype=float32`, `reps=50`:

| Optimizer | Time (ms/step) |
| --- | ---: |
| `SGD (mu=0.9)` | `1.2280` |
| `Adam` | `3.1038` |
| `AdamW` | `3.4017` |
| `RMSprop` | `2.1415` |
| `Adagrad` | `1.7869` |

---

## 5. Known Limitations & Deferred Work

- CPU-only (`device="cpu"`), NumPy as sole runtime dependency.
- LR schedulers, training loop engine, DataLoader, CNNs, regularization layers, file serialization, backend API, and frontend are deferred to later phases.
- No remote repository, commit, or push created.
