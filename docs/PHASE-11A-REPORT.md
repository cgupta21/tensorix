# TENSORIX Phase 11A Report — Final Acceptance & Security Closure

**Version:** `0.11.0.dev0`  
**Date:** 2026-12-27  
**Environment:** Windows 11 (`AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD`), Python `3.13.17`, NumPy `2.5.5` (sole core runtime dependency)

---

## 1. Full 54,000-Image MNIST CNN Acceptance

Reusing the MD5-verified official MNIST IDX files in `datasets/mnist/` (gitignored), the CNN (`Conv2d(1→8, k=3, p=1) → ReLU → MaxPool2d(2) → Conv2d(8→16, k=3, p=1) → ReLU → MaxPool2d(2) → Flatten → Linear(784→10)`) was trained on the **full 54,000-image training split** using `benchmarks/run_mnist_cnn_full.py` (`seed=42`, `epochs=6`, `batch_size=128`, `Adam(lr=0.005)`, `CosineAnnealingLR`).

- **Model selection note:** Architecture and hyperparameters were selected using the `6,000`-image validation split only.
- **Disclosure:** The official `10,000`-image MNIST test set was previously evaluated once during Phase 11 on the smaller `12,000`-sample CNN run (`97.23%`) and Dense MLP (`98.35%`).

| Metric | Value |
| --- | ---: |
| Parameters | `9,098` |
| Train / Val / Test | `54,000` / `6,000` / `10,000` |
| Training time | `115.47 s` (~`19.2 s/epoch`) |
| Final validation accuracy | `98.73%` |
| **Official test accuracy** | **`98.84%`** (target `98%+`: **PASS, +0.84%**) |
| Test macro Precision / Recall / F1 | `0.9884 / 0.9883 / 0.9883` |
| Test weighted Precision / Recall / F1 | `0.9884 / 0.9884 / 0.9884` |
| Restored-model inference max diff | `0.000e+00` (`64` test images) |

Raw epoch curves and the `10×10` confusion matrix are saved in `benchmarks/mnist_cnn_full_results.json`.

---

## 2. Memory & Graph Release Verification (RSS vs `tracemalloc`)

Measured across `200` iterations of `64×64` matmul + `tanh` + `mean` + `backward` after `100` warmup iterations:

| Tracker | Measurement |
| --- | ---: |
| Process **RSS** | `33.53 MiB → 34.26 MiB` (`delta = +0.73 MiB`) |
| Python **`tracemalloc`** | `delta = +0.05 KiB`, `peak = 298.98 KiB` |

The flat `tracemalloc` delta confirms no computational graph or tensor reference leaks across repeated forward/backward cycles; the small `+0.73 MiB` RSS delta reflects OS/allocator high-water retention rather than unbounded growth.

---

## 3. Separate Coverage Report

Core (`tensorix`) and backend (`server`) coverage were measured independently (`169 passed` each, 1 non-blocking `StarletteDeprecationWarning` on `httpx` vs `httpx2`):

| Scope | Statements | Missed | Branches | Partial | Coverage | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Core (`tensorix`)** | `4,441` | `296` | `1,356` | `231` | **`90.60%`** | **PASS** (`>= 90%`) |
| **Backend (`server`)** | `1,036` | `312` | `268` | `55` | **`64%`** | Reported separately |

*Note on `server/worker.py` (`94` stmts, `0%` in coverage):* The worker executes inside an isolated `subprocess.Popen` (`python -m server.worker ...`) during `test_backend_api.py`, so `pytest --cov=server` does not attach to the child process.

---

## 4. Security Verification & Dependency Audit

| Check | Result |
| --- | --- |
| Accidental secrets / keys scan (`tensorix/`, `server/`, `web/src/`) | **0 findings** |
| `npm --prefix web audit --omit=dev` | **0 critical, 0 high, 1 moderate** |
| Python `pip-audit` | Not installed in `.venv` (not auto-installed) |
| Model / checkpoint deserialization | JSON + NPZ with `allow_pickle=False`; no `pickle`, `eval`, or `exec` |
| Auth / Host / Origin / Path Traversal / Resource limits | Verified in `tests/integration/test_backend_api.py` and `server/{security,config,database}.py` |

### Moderate Frontend Advisory (Documented, Not Force-Upgraded)
- Package: `echarts <6.1.0` (`node_modules/echarts`)
- Advisory: `GHSA-fgmj-fm8m-jvvx` (moderate severity, XSS)
- Remediation requires a breaking major version upgrade (`echarts@6.1.0`). Per Phase 11A policy, unsafe forced upgrades were not applied.

---

## 5. Quality Gates

| Gate | Result |
| --- | --- |
| `ruff format --check .` | **PASS** (`140 files already formatted`) |
| `ruff check .` | **PASS** (`All checks passed!`) |
| `mypy tensorix server` | **PASS** (`Success: no issues found in 60 source files`) |
| `pytest --cov=tensorix` | **PASS** (`169 passed`, **`90.60%`** coverage) |
| `pytest --cov=server --cov-fail-under=0` | **PASS** (`169 passed`, `64%` coverage) |
| `git diff --check` | **PASS** (no whitespace errors) |

---

## 6. Remaining Release Blockers & Limitations

1. **Moderate `echarts` advisory (`GHSA-fgmj-fm8m-jvvx`):** Requires planned migration to `echarts@6.1.0` (breaking major upgrade) in a future release.
2. **Python vulnerability audit (`pip-audit`):** Not installed in `.venv`; run `pip-audit` in CI/release environments before shipping.
3. **Subprocess coverage for `server/worker.py`:** Consider enabling multiprocessing/subprocess coverage collection if higher reported backend coverage is required.
4. **CPU-only backend:** No GPU acceleration in `v1.0.0` scope; NumPy remains the sole core runtime dependency.
5. **No commits/remote/deployment:** Repository remains clean locally on `main` without commits or remotes.
