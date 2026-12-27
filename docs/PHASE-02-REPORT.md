# TENSORIX Phase 02 Report — Tensor Engine

**Date:** 2026-12-27  
**Workspace:** `C:\CG_PROJECT\TENSORIX`  
**Package Version:** `0.2.0.dev0`  
**Git Branch:** `main` (no commits, no remote)

---

## 1. Foundation Correction

- Replaced deprecated TOML table license metadata in `pyproject.toml` with SPDX-compatible:
  - `license = "MIT"`
  - `license-files = ["LICENSE"]`
  - `authors = [{ name = "Chandan Kumar Gupta" }]`
- Added standard MIT [LICENSE](file:///c:/CG_PROJECT/TENSORIX/LICENSE) with confirmed copyright ownership: `Copyright (c) 2026 Chandan Kumar Gupta`.
- Preserved the existing Python 3.13.17 `.venv` and dependencies (`numpy==2.5.5` runtime only).

---

## 2. Implemented Components

### `tensorix/core/tensor.py`
- `Tensor` class backed by private `_data: np.ndarray` (`__slots__ = ("_data", "_device")`, `__array_priority__ = 1000`).
- Construction from Python scalars (`bool`, `int`, `float`), sequences, NumPy arrays, and `Tensor` instances.
- Properties: `shape`, `ndim`, `size`, `dtype`, `strides`, `device` (`"cpu"` only).
- Conversion & copy methods: `.numpy(copy=True)`, `__array__(dtype=None, copy=None)`, `.tolist()`, `.item()`, `.clone()`, `.astype(dtype, copy=True)`.
- Container & representation protocols: `__getitem__` (integer, negative, slice, boolean mask, Tensor, advanced indexing), `__len__`, `__iter__`, `__bool__`, `__repr__`, `__str__`.
- Operator overloads (`+`, `-`, `*`, `/`, `//`, `%`, `**`, `@`, unary `-`, `+`, `abs`, comparisons) and reflected scalar/NumPy-array dispatch.
- Fluent method wrappers delegating cleanly to pure functional ops in `tensorix/core/ops.py` so Phase 03 autograd can attach graph nodes cleanly.

### `tensorix/core/creation.py`
- `tensor`, `zeros`, `ones`, `empty`, `full`
- `zeros_like`, `ones_like`, `full_like`
- `eye`, `arange`, `linspace`
- `rand`, `randn`, `randint` (reusing Phase 01 `numpy.random.Generator` PCG64 helpers)

### `tensorix/core/ops.py`
- **Arithmetic:** `add`, `sub`, `mul`, `true_div`, `floor_div`, `mod`, `pow`, `neg`, `pos`, `abs`, `matmul`, `dot`
- **Comparisons:** `eq`, `ne`, `lt`, `le`, `gt`, `ge` (always returning `bool` tensors)
- **Unary math:** `exp`, `log`, `sqrt`, `sin`, `cos`, `tanh`
- **Reductions:** `sum`, `mean`, `min`, `max`, `var`, `std`, `argmin`, `argmax` (with `axis` and `keepdims` support; `var`/`std` support `ddof`)
- **Shape manipulation:** `reshape`, `flatten`, `squeeze`, `unsqueeze`, `transpose`, `permute`
- **Combining/splitting:** `concatenate`, `stack`, `split`

All public symbols are exported through `tensorix.core` and top-level `tensorix/__init__.py`.

---

## 3. Dtype Promotion & Storage Semantics

### Dtype Rules
- Canonical supported dtypes: `float32`, `float64`, `int32`, `int64`, `bool`.
- Standard promotion ordering: `bool < int32 < int64 < float32 < float64`, with mixed `int64` + `float32` promoting to `float64`.
- True division (`/`), unary math (`exp`, `log`, `sqrt`, `sin`, `cos`, `tanh`), and statistical reductions (`mean`, `var`, `std`) promote integer/bool inputs to floating-point (`float64` for `int64`, else `default_float_dtype`).
- `argmin` / `argmax` always return `int64` index tensors; comparisons always return `bool` tensors.
- `sum` on `bool` promotes to `int64`.
- Python `int` scalars default to `int64` (`default_int_dtype`), so mixing `int32` tensor with a Python `int` promotes to `int64` (and `float64` for true division).

### Storage & Aliasing Semantics
- Construction (`Tensor(...)`, `tensor(...)`) copies source arrays by default (`copy=True`).
- `.numpy()` returns an independent writeable copy by default (`copy=True`).
- `.numpy(copy=False)` and `__array__(copy=False)` return **read-only** zero-copy views (`flags.writeable == False`).
- `.clone()` always returns an independent deep copy.
- Ragged/inhomogeneous sequences raise `ShapeError`; object/unsupported dtypes raise `DTypeError`; non-CPU devices raise `DeviceError`.

### Numerical Edge Cases
- NumPy `RuntimeWarning`s are **not** suppressed.
- Division by zero, `log(0)`, `log(<0)`, `sqrt(<0)`, and `exp` overflow follow IEEE-754 semantics (`inf`, `-inf`, `nan`) with warnings emitted.
- Empty reductions: `sum` returns `0`; `mean`/`var`/`std` return `nan` (with warning); `min`, `max`, `argmin`, `argmax` raise `ShapeError`.

---

## 4. Quality Gates & Verification Results

| Check | Result | Summary |
| --- | --- | --- |
| `python -m ruff format --check .` | PASS | `34 files already formatted` |
| `python -m ruff check .` | PASS | `All checks passed!` |
| `python -m mypy tensorix` | PASS | `Success: no issues found in 19 source files` |
| `python -m pytest -q` | PASS | `99 passed in 1.63s` |
| `python -m pytest --cov=tensorix --cov-report=term-missing` | PASS | `99 passed in 2.59s`; **95.76%** total coverage (962 stmts, 30 missed, 216 branches, 20 partial) |
| `python benchmarks/bench_tensor_engine.py` | PASS | See measurements below |
| `git diff --check` | PASS | Clean |

### Test Coverage Breakdown
- `tests/unit/test_tensor.py` — construction, properties, copy/read-only semantics, `__array__`, `__array_priority__`, container protocol.
- `tests/unit/test_creation.py` — all 14 creation factories, deterministic RNG, invalid input errors.
- `tests/unit/test_ops.py` — arithmetic/reflected ops, matmul/dot across ranks, comparisons, unary math, reductions, shape ops, combine/split, indexing, numerical edge cases & warnings, and Hypothesis broadcasting/reduction parity tests.

---

## 5. CPU Benchmark Measurements

Executed via `benchmarks/bench_tensor_engine.py`:
- **Hardware:** AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD
- **OS:** Windows-11-10.0.26300-SP0
- **Python / NumPy / TENSORIX:** `3.13.17` / `2.5.5` / `0.2.0.dev0`
- **Settings:** `dtype=float32`, `warmup=5`, `reps=50`

| Operation | Shape | TENSORIX (ms) | NumPy (ms) | Ratio |
| --- | --- | ---: | ---: | ---: |
| `creation_zeros` | `(512, 512)` | 0.0089 | 0.0092 | 0.97x |
| `elementwise_add` | `(512, 512)` | 0.1873 | 0.2038 | 0.92x |
| `elementwise_mul` | `(512, 512)` | 0.1951 | 0.2051 | 0.95x |
| `matmul` | `(512, 512) @ (512, 512)` | 1.1423 | 1.0362 | 1.10x |
| `broadcast_add` | `(256, 512) + (512,)` | 0.0288 | 0.0221 | 1.31x |
| `reduction_sum` | `(512, 512)` | 0.0585 | 0.0586 | 1.00x |
| `reduction_mean_axis1` | `(512, 512)` | 0.0571 | 0.0575 | 0.99x |

*Note: Ratios below 1.0x reflect normal single-run CPU jitter on sub-millisecond operations; TENSORIX adds lightweight Python dispatch overhead on top of NumPy and does not claim performance superiority over direct NumPy.*

---

## 6. Limitations & Deferred Work

- **CPU-only execution** for v1.0.0 (`device="cpu"`).
- **No autograd yet:** `requires_grad`, computational graph nodes, and `.backward()` are deferred to **Phase 03**.
- **No in-place mutation methods** (e.g., `add_`, `__setitem__`) yet, preserving safe immutable functional semantics before autograd version-tracking is introduced.
- **No neural network layers, optimizers, losses, serialization, backend API, or frontend** implemented yet.
- **No remote repository, commit, or push** created.
