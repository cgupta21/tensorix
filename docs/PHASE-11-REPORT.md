# TENSORIX Phase 11 Report — Numerical Correctness, Performance & Security

**Date:** 2026-12-27  
**Workspace:** `C:\CG_PROJECT\TENSORIX`  
**Package Version:** `0.11.0.dev0`  
**Git Branch:** `main` (no commits, no remote)

---

## 1. Real MNIST Verification (`docs/MNIST-BENCHMARK.md`)

- Downloaded & MD5-verified official MNIST IDX files under gitignored `datasets/mnist/`.
- **Dense MLP (`235,146` params, 54k train, 6 ep, `23.30s`):** **`98.35%`** official test accuracy (`reload_max_diff=0.000e+00`). **Exceeded 95%+ target.**
- **CNN (`9,098` params, 12k bounded train subset, 5 ep, `24.94s`):** **`97.23%`** official test accuracy (`reload_max_diff=0.000e+00`). (`0.77%` below `98%+` target on bounded 12k run.)

---

## 2. Numerical Correctness (`docs/NUMERICAL-CORRECTNESS.md`)

- All differentiable tensor, autograd, neural network, loss, pooling, convolution, and normalization operations verified with independent analytical formulas and `float64` central finite-difference `gradcheck`.
- Zero mathematical defects found. Deterministic checkpoint resume (Dropout + BatchNorm + optimizer + scheduler + RNG + DataLoader) verified exact parity.

---

## 3. Performance & Memory (`docs/PERFORMANCE-BENCHMARKS.md`)

- **Graph leak check (`200` iters, `64×64` matmul+tanh+mean):** `delta = 0.03 KiB`, `peak = 295.80 KiB`.
- **Dense MLP training:** `29,635.6 samples/s`, peak `0.89 MiB`.
- **CNN training (`28×28`):** `3,982.5 imgs/s`, peak `6.79 MiB`.

---

## 4. Security Review

- Model & checkpoint serialization: strict schema version, `allow_pickle=False`, explicit built-in layer allowlist, size cap, atomic `os.replace`. No `pickle`, `eval`, or dynamic imports.
- Backend API: loopback default (`127.0.0.1:8000`), constant-time bearer auth, Host/Origin checks, regex ID validation, bounded request/dataset/job/SSE limits, restart recovery.
- Dataset files (`datasets/mnist/`) remain excluded from Git via `.gitignore`.
- No credentials, API keys, or sensitive files committed.

---

## 5. Quality Gates

- `ruff format --check .` & `ruff check .`: PASS
- `mypy tensorix server`: PASS (**60 source files**, 0 errors)
- `pytest -q`: PASS (**169 passed**)
- `git diff --check`: PASS (clean)
- Core `tensorix` runtime dependency: **`numpy` only**.
- No commits, pushes, or deployments created.
