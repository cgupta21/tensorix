# TENSORIX Architecture

> **Status:** Updated in Phase 08 (`0.8.0.dev0`).  
> **Scope for v1.0.0:** CPU-only execution backed by NumPy.

## 1. Guiding Principles

1. **NumPy as Numerical Backend, Not ML Backend:** NumPy `ndarray` provides contiguous CPU memory, vectorized arithmetic, BLAS-backed matrix multiplication, and broadcasting primitives. All ML abstractions—tensors, autograd graphs, layers, optimizers, losses, metrics, dataloaders, and serialization—are implemented independently inside `tensorix`.
2. **CPU-Only Scope for v1.0.0:** The only supported device in v1.0.0 is `"cpu"`. Configuration and validation reject unsupported devices explicitly with `DeviceError`, while keeping device metadata explicit on future `Tensor` objects so the API remains extensible.
3. **Explicit Contracts and Typed Interfaces:** Every public module uses strict static typing (`mypy --strict`), ships PEP 561 type metadata (`py.typed`), and raises framework-specific exceptions inheriting from `TensorixError`.
4. **Zero Import Side Effects:** Importing `tensorix` does not configure global logging handlers, seed global RNGs, mutate environment variables, or perform filesystem/network I/O.
5. **Reproducibility by Design:** Randomness is routed through explicit `numpy.random.Generator` (PCG64) instances rather than legacy global `np.random.*` calls.

---

## 2. Package Architecture and Module Boundaries

```text
tensorix/
├── config.py          # Immutable runtime config, defaults, and context manager
├── dtypes.py          # Canonical dtype definitions and promotion rules
├── exceptions.py      # Framework exception hierarchy (TensorixError base)
├── core/              # Tensor storage, metadata, views, creation & primitive ops
├── autograd/          # Dynamic DAG nodes, backward engine, grad_fn registry
├── nn/                # Module base, Parameter, layers, activations, init
├── optim/             # Optimizer base, SGD/Momentum, Adam/AdamW, LR schedulers
├── losses/            # Numerically stable loss functions
├── data/              # Dataset, Subset, BatchSampler, DataLoader
├── training/          # Trainer loop, callbacks, checkpointing hooks
├── metrics/           # Stateless & stateful evaluation metrics
├── serialization/     # Safe state-dict & checkpoint serialization (no pickle)
└── utils/             # Deterministic RNG helpers & structured JSON logging
```

Dependency direction is strictly layered to prevent circular imports:

```mermaid
flowchart TD
    utils["utils / config / dtypes / exceptions"]
    core["core (Tensor)"]
    autograd["autograd (DAG & Backward)"]
    nn["nn (Module & Parameter)"]
    losses["losses"]
    optim["optim"]
    data["data"]
    metrics["metrics"]
    training["training"]
    serialization["serialization"]

    core --> utils
    autograd --> core
    nn --> autograd
    losses --> autograd
    optim --> nn
    data --> core
    metrics --> core
    training --> nn
    training --> losses
    training --> optim
    training --> data
    training --> metrics
    serialization --> nn
    serialization --> optim
```

---

## 3. Data Type Conventions

TENSORIX v1.0.0 standardizes on five canonical NumPy dtypes:

| Category | Canonical Dtype | Alias | Notes |
| --- | --- | --- | --- |
| Floating-point | `float32` | `FLOAT32` | Default floating dtype (`default_float_dtype`) |
| Floating-point | `float64` | `FLOAT64` | Recommended for gradient checking & high precision |
| Integer | `int32` | `INT32` | Compact indices/labels |
| Integer | `int64` | `INT64` | Default integer dtype (`default_int_dtype`) |
| Boolean | `bool` | `BOOL` | Masks and logical predicates |

### Promotion Rules

- Identical dtypes preserve their type.
- Total precision ordering: `bool < int32 < int64 < float32 < float64`.
- Mixed `int64` + `float32` promotes to `float64` to avoid silent 24-bit mantissa truncation of 64-bit integers.
- Unsupported dtypes (e.g., `float16`, `complex64`, `uint8`) raise `DTypeError`.

---

## 4. Tensor Engine Design (Implemented: Phase 02)

`tensorix/core/` implements the CPU-only tensor engine across three focused modules:

- `tensor.py` — `Tensor` wrapper over private `_data: np.ndarray` with properties
  (`shape`, `ndim`, `size`, `dtype`, `strides`, `device`), safe conversion methods
  (`numpy(copy=True/False)`, `__array__`, `tolist`, `item`, `clone`, `astype`),
  high `__array_priority__ = 1000`, and operator dispatch delegating to `ops.py`.
- `creation.py` — factories (`tensor`, `zeros`, `ones`, `empty`, `full`,
  `zeros_like`, `ones_like`, `full_like`, `eye`, `arange`, `linspace`) and
  deterministic RNG factories (`rand`, `randn`, `randint`) using Phase 01's
  `numpy.random.Generator` infrastructure.
- `ops.py` — pure functional vectorized operations covering arithmetic (with
  reflected scalar ops), `matmul`/`dot`, comparisons, unary math (`exp`, `log`,
  `sqrt`, `sin`, `cos`, `tanh`), reductions (`sum`, `mean`, `min`, `max`, `var`,
  `std`, `argmin`, `argmax`), shape manipulation (`reshape`, `flatten`, `squeeze`,
  `unsqueeze`, `transpose`, `permute`), `concatenate`, `stack`, and `split`.

Storage & interoperability invariants:
- Construction and `.numpy()` copy by default (`copy=True`) to prevent unintended
  storage aliasing or external mutation of internal arrays.
- Explicit zero-copy `.numpy(copy=False)` and `__array__(copy=False)` return
  **read-only** views (`flags.writeable == False`).
- Pure functional op boundaries keep Phase 03 ready to attach dynamic autograd
  graph nodes without rewriting core arithmetic semantics.
- NumPy `RuntimeWarning`s (division by zero, `log(0)`, `sqrt(<0)`, overflow,
  empty `mean`) are **not** silently swallowed.
- Shape mismatches raise `ShapeError`; unsupported dtype conversions raise
  `DTypeError`; non-CPU devices raise `DeviceError`.

---

## 5. Dynamic Computational Graph Architecture (Implemented: Phase 03)

TENSORIX uses a **define-by-run (dynamic)** directed acyclic graph (DAG):

1. Each differentiable forward op executes eagerly on NumPy arrays.
2. When gradient tracking is enabled (`grad_enabled()`) and at least one input has `requires_grad=True`, the op creates a lightweight `Node` (`Function` subclass) storing:
   - References to input `Tensor` objects (preserving graph edges).
   - Minimal saved tensors/scalars required to compute local vector-Jacobian products (VJPs).
   - The `backward(grad_output)` rule returning one gradient per input.
3. The output tensor stores `_grad_fn = node` and `requires_grad = True`.
4. Non-differentiable outputs (e.g., comparisons, `argmax`, integer casts) detach cleanly with `requires_grad = False`.
5. Context managers (`no_grad()`, `enable_grad()`) toggle graph construction locally with guaranteed restoration on exceptions.

```mermaid
flowchart LR
    x["Tensor x (leaf)"] --> add["AddNode"]
    w["Tensor w (leaf)"] --> mul["MulNode"]
    x --> mul
    mul --> add
    add --> loss["Tensor loss (root)"]
```

---

## 6. Reverse-Mode Automatic Differentiation (Implemented: Phase 03)

Given a scalar root tensor `y` (or an explicit `grad_output` matching `y.shape` for non-scalar outputs):

1. **Topological Sort:** Perform an iterative DFS (avoiding Python recursion depth limits on deep graphs) from the root tensor to produce a reverse topological ordering of reachable nodes.
2. **Seed Gradient:** Initialize `grads[y] = ones_like(y)` if `y` is scalar and no explicit gradient was supplied; raise `AutogradError` for non-scalar roots without explicit `grad_output`.
3. **Reverse Sweep:** For each node in reverse topological order:
   - Pop its accumulated upstream gradient `grad_out`.
   - Call `node.backward(grad_out)` to obtain local VJPs for each input.
   - Skip `None` gradients (non-differentiable inputs or `requires_grad=False`).
   - Accumulate each input's gradient into `grads[inp]` (never overwrite).
4. **Leaf Accumulation:** For leaf tensors with `requires_grad=True`, accumulate into `leaf.grad` (`leaf.grad = g` if `None`, else `leaf.grad += g`).
5. **Graph Release:** Unless `retain_graph=True`, clear saved tensors and node references after backward completes so memory is reclaimed promptly.

---

## 7. Gradient Accumulation and Broadcasting Rules

### Accumulation
- **Fan-out:** When a tensor `x` feeds into multiple operations (`y = f(x) + g(x)`), its total gradient is the sum of all upstream contributions: $\frac{\partial L}{\partial x} = \sum_i \frac{\partial L}{\partial u_i} \frac{\partial u_i}{\partial x}$.
- **Multi-step accumulation:** Calling `.backward()` multiple times without zeroing `.grad` sums gradients across micro-batches. Optimizers and users explicitly call `zero_grad()` to reset.

### Broadcasting Reduction (Unbroadcasting)
When a forward op broadcasts an input of shape `target_shape` to `out_shape`:
1. Left-pad `target_shape` with leading `1`s to match `len(out_shape)`.
2. Sum `grad_output` over:
   - All leading axes added by broadcasting (`axis=0..delta-1`).
   - Every axis where the padded `target_shape[i] == 1` and `out_shape[i] > 1` (using `keepdims=True`).
3. Reshape back to the original `target_shape`.

This ensures every `backward()` rule returns gradients whose shapes strictly match their corresponding forward inputs.

---

## 8. Neural Network Module and Parameter System (Implemented: Phase 04)

- **`Parameter`:** A `Tensor` subclass marked as trainable (`requires_grad=True` by default) and automatically discovered by its owning `Module`.
- **`Module`:** Base class managing:
  - `_parameters: dict[str, Parameter | None]`
  - `_buffers: dict[str, Tensor | None]` (non-trainable state such as running stats)
  - `_modules: dict[str, Module]` (nested child modules)
  - Recursive helpers: `parameters()`, `named_parameters()`, `modules()`, `named_modules()`, `buffers()`, `state_dict()`, `load_state_dict()`.
  - Mode switching: `train()` and `eval()` propagated recursively to all submodules.
  - Hook-friendly `__call__` delegating to `forward()`.

---

## 9. Optimizer Architecture (Implemented: Phase 05)

- **`Optimizer` base class:** Accepts an iterable of `Parameter`s (or parameter-group dicts) and stores:
  - `param_groups: list[dict[str, Any]]` (hyperparameters such as `lr`, `weight_decay`, betas, eps).
  - `state: dict[int, dict[str, Any]]` (per-parameter buffers like momentum velocity, Adam first/second moments).
- Standard interface:
  - `zero_grad(set_to_none: bool = True)`
  - `step()` (executed inside `no_grad()` so parameter updates are never recorded on the graph)
  - `state_dict()` / `load_state_dict()` for reproducible checkpoint resume.
- Planned v1.0.0 optimizers: `SGD` (with momentum & weight decay), `Adam`, `AdamW`, plus learning rate schedulers.

---

## 10. Numerical Stability Requirements

1. **Log-Sum-Exp Shift:** `softmax` and `log_softmax` subtract `max(x, axis=..., keepdims=True)` before exponentiation to prevent overflow/underflow.
2. **Fused Cross-Entropy:** Compute cross-entropy from raw logits using `log_softmax` rather than `log(softmax(x))`.
3. **Epsilon Guards:** Division, square-root, normalization layers, and adaptive optimizers (Adam/AdamW) apply explicit configurable `eps` guards.
4. **Safe Logs & Clamping:** Binary cross-entropy clamps probabilities away from `0` and `1` or uses the numerically stable logits formulation (`max(x, 0) - x * y + log(1 + exp(-|x|))`).
5. **Finite-Check Gradient Verification:** All analytical backward rules will be verified against central finite differences in `float64` with explicit tolerances.
6. **Explicit Error Reporting:** Where contracts forbid `NaN` or `Inf`, operations raise `NumericalError` instead of silently propagating invalid state.

---

## 11. Security and Serialization Policy (Implemented: Phase 06)

Model and checkpoint persistence will avoid Python `pickle` by default. Checkpoints will use structured metadata (JSON) paired with NumPy archive arrays (`np.savez` / `allow_pickle=False`) with strict schema/version validation, raising `SerializationError` on malformed or incompatible files.
