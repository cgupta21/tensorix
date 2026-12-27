# TENSORIX Phase 03 Report — Automatic Differentiation

**Date:** 2026-12-27  
**Workspace:** `C:\CG_PROJECT\TENSORIX`  
**Package Version:** `0.3.0.dev0`  
**Git Branch:** `main` (no commits, no remote)

---

## 1. Autograd Architecture

Implemented under `tensorix/autograd/`:
- **`mode.py`:** Thread- and async-task-local gradient tracking via `contextvars.ContextVar` (`is_grad_enabled`, `no_grad`, `enable_grad`, `set_grad_enabled`), nested and exception-safe.
- **`node.py`:** `Node` storing `op_name`, `inputs`, `output_id`, `backward_fn`, and defensively copied `saved` arrays (`release()` clears references when `retain_graph=False`); `unbroadcast(grad, target_shape)`.
- **`engine.py`:** Iterative DFS post-order topological sort (no Python recursion limits) and reverse-sweep gradient accumulation using a local `pending` dict separate from persistent `leaf.grad`.
- **`functions.py`:** Vector-Jacobian product (VJP) backward rules for all differentiable operations.
- **`gradcheck.py`:** Central finite-difference checker in `float64` with explicit `atol`/`rtol` reporting `NumericalError` on mismatch.

### Tensor Integration (`tensorix/core/tensor.py`)
Added `requires_grad`, `grad`, `grad_fn`, `is_leaf`, `backward(gradient=None, retain_graph=False)`, `detach()`, `zero_grad()`, and `requires_grad_(mode=True)`. Only floating-point tensors may require gradients (`DTypeError` otherwise). `requires_grad_()` is restricted to leaf tensors (`AutogradError` otherwise).

---

## 2. Supported Differentiable Operations & Backward Conventions

- **Arithmetic:** `add`, `sub`, `mul`, `true_div`, `pow`, `neg`, `pos`, `abs`
  - `abs` subgradient convention: `np.sign(x)` (`0` at `x == 0`).
  - `floor_div`, `mod`: nondifferentiable; outputs are detached (`requires_grad=False`).
- **Linear algebra:** `matmul` (1-D, 2-D, batched N-D with broadcasting) and `dot` (0-D, 1-D, 2-D, N-D).
- **Unary math:** `exp`, `log`, `sqrt`, `sin`, `cos`, `tanh`.
- **Reductions:** `sum`, `mean`, `min`, `max`, `var` (`ddof`), `std` (`ddof`).
  - `min`/`max` tie-breaking convention: split upstream gradient equally across all tied extrema.
  - `argmin`/`argmax`: nondifferentiable (`int64` outputs, detached).
- **Shape manipulation:** `reshape`, `flatten`, `squeeze`, `unsqueeze`, `transpose`, `permute`.
- **Combining/splitting:** `concatenate`, `stack`, `split`.
- **Indexing:** `__getitem__` (integer, negative, slice, boolean mask, Tensor/advanced indices) using `np.add.at` so repeated indices accumulate gradients instead of overwriting.
- **Dtype casting:** Floating-point `astype` propagates gradients back to the source dtype; casting to integer/bool detaches cleanly.
- **Comparisons:** `eq`, `ne`, `lt`, `le`, `gt`, `ge` are nondifferentiable (`bool` outputs, detached).

Higher-order derivatives are outside Phase 03: backward runs inside `no_grad()` on raw NumPy arrays.

---

## 3. Mutation Safety & Graph Lifecycle

- Every NumPy array stored in `Node.saved` is defensively copied on forward, so even bypassing read-only flags on an exported view cannot corrupt backward computation.
- Index arrays passed to `__getitem__` are copied before storage in `Node.saved`.
- Only **leaf** tensors with `requires_grad=True` accumulate persistent `.grad`; non-leaf tensors do not retain `.grad`.
- When `retain_graph=False` (default), visited nodes release `inputs` and `saved` immediately after backward; calling `backward()` again on a released graph raises `AutogradError`.
- Repeated `backward()` calls accumulate into existing `leaf.grad` until `zero_grad()` is called.
- Explicit upstream `gradient` must be a floating-point `Tensor` matching `root.shape`; non-scalar roots without `gradient` raise `AutogradError`.
- NumPy `RuntimeWarning`s and IEEE-754 `inf`/`nan` outputs are preserved without suppression or gradient clipping.

---

## 4. Verification Results

| Check | Result | Summary |
| --- | --- | --- |
| `python -m ruff format --check .` | PASS | `44 files already formatted` |
| `python -m ruff check .` | PASS | `All checks passed!` |
| `python -m mypy tensorix` | PASS | `Success: no issues found in 24 source files` |
| `python -m pytest -q` | PASS | `113 passed` (incl. `float64` `gradcheck`, Hypothesis broadcasting, deep graph depth=1500, thread isolation, linear regression integration) |
| `python -m pytest --cov=tensorix --cov-report=term-missing` | PASS | **93.47%** total coverage (1,460 stmts, 71 missed, 346 branches, 35 partial) |
| `python examples/autograd_basics.py` | PASS | Scalar AD (`8.0`), chain rule, accumulation (`[2,4,6] -> [4,8,12]`), linear regression (`w=3.0000`, `b=-1.2000`) |
| `git diff --check` | PASS | Clean |

---

## 5. Autograd CPU Benchmarks

Executed via `benchmarks/bench_autograd.py` (`Windows-11-10.0.26300-SP0`, `AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD`, Python `3.13.17`, NumPy `2.5.5`, TENSORIX `0.3.0.dev0`):

| Measurement | Config | Time |
| --- | --- | ---: |
| Forward (`no_grad`) | `(256, 256)`, `float32`, `reps=30` | `0.2851 ms` |
| Forward (with grad) | `(256, 256)`, `float32`, `reps=30` | `0.4375 ms` |
| Backward | `(256, 256)`, `float32`, `reps=30` | `0.9209 ms` |
| Deep graph forward | `depth=1000`, `float64` | `9.5588 ms` |
| Deep graph backward | `depth=1000`, `float64` | `3.8602 ms` |
| Create + backward + release | `(32, 32)`, `float32`, `reps=100` | `0.0491 ms/iter` |

---

## 6. Known Limitations & Deferred Work

- CPU-only (`device="cpu"`).
- First-order reverse-mode AD only (no higher-order derivatives).
- Formal `nn.Module`/`Parameter`, layers, losses, optimizers, serialization, backend API, and frontend remain deferred to Phases 04+.
- No remote repository, commit, or push created.
