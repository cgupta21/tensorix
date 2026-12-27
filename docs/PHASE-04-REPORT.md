# TENSORIX Phase 04 Report — Neural Network Layers

**Date:** 2026-12-27  
**Workspace:** `C:\CG_PROJECT\TENSORIX`  
**Package Version:** `0.4.0.dev0`  
**Git Branch:** `main` (no commits, no remote)

---

## 1. Targeted Autograd Acceptance Checks

Added `tests/unit/test_autograd_acceptance.py` before building `tensorix/nn/`:
- `pos` and multi-axis reductions (`sum(axis=(0, 2))`, `mean(axis=(0, 2), keepdims=True)`, `std(axis=1, ddof=1)`) — passed `float64` `gradcheck`.
- Batched broadcast `matmul` (`(2, 1, 3, 4) @ (1, 2, 4, 2)`) and N-D `dot` (2-D/1-D, 1-D/2-D, 3-D/3-D) — passed `gradcheck`.
- `min` tie-breaking (`[0.0, 0.5, 0.5, 0.0]`) and shared-branch `retain_graph=True` accumulation — passed.
- Mutation of external NumPy index arrays (1-D and tuple) after forward, before backward — verified protected by defensive copies.
- **Defect fixed during Phase 04 lint check:** removed a duplicate autograd property/method block accidentally present in `tensorix/core/tensor.py`. No mathematical or graph defects were found in Phase 03.

---

## 2. Implemented Neural Network APIs (`tensorix/nn/`)

- **`parameter.py`:** `Parameter(Tensor)` — floating-point leaf tensor with identity-preserving, no-grad, defensively copying `set_data()`.
- **`module.py`:** `Module` — automatic parameter/child-module registration, cycle rejection (`ConfigurationError`), reassignment/deletion cleanup, ordinary `Tensor` attributes excluded from registration, deduplicated `parameters()`/`named_parameters()`/`modules()`/`named_modules()`/`children()`/`named_children()`, `count_parameters()`, recursive `train()`/`eval()`, `zero_grad()`, hierarchical `__repr__`, and atomic `state_dict()`/`load_state_dict()`.
- **`containers.py`:** `Sequential`, `ModuleList`, `ParameterList`.
- **`layers.py`:** `Linear(in_features, out_features, bias=True)`, `Flatten(start_dim=1, end_dim=-1)`, `Identity`, `ReLU`, `LeakyReLU(negative_slope=0.01)`, `Sigmoid`, `Tanh`, `GELU(approximate="tanh")`, `Softmax(axis=-1)`, `LogSoftmax(axis=-1)`.
- **`functional.py`:** functional counterparts for all 7 activations preserving the custom autograd graph.
- **`init.py`:** `calculate_gain`, `zeros_`, `ones_`, `constant_`, `uniform_`, `normal_`, `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`.

---

## 3. Initialization & Activation Formulas

### Initializers
- **Xavier/Glorot:** $\text{std} = \text{gain} \cdot \sqrt{\frac{2}{\text{fan\_in} + \text{fan\_out}}}$; uniform bound $\sqrt{3} \cdot \text{std}$.
- **Kaiming/He:** $\text{std} = \frac{\text{gain}}{\sqrt{\text{fan}}}$ (`fan_in` or `fan_out`); uniform bound $\sqrt{3} \cdot \text{std}$.
- **Linear defaults:** `weight` initialized with `kaiming_uniform_(a=sqrt(5))`; `bias` with `uniform_(-1/sqrt(fan_in), 1/sqrt(fan_in))`.

### Activations & Numerical Stability
- **ReLU:** $\max(0, x)$; subgradient convention `0` at $x = 0$.
- **LeakyReLU:** $x$ for $x > 0$, $\alpha x$ otherwise; subgradient convention $\alpha$ at $x \le 0$.
- **Sigmoid:** piecewise stable branch (`1/(1+exp(-x))` for $x \ge 0$, `exp(x)/(1+exp(x))` for $x < 0$).
- **Tanh:** delegates to `tensorix.core.ops.tanh`.
- **GELU:** Hendrycks–Gimpel `tanh` approximation composed from differentiable `Tensor` ops: $0.5 x (1 + \tanh(\sqrt{2/\pi}(x + 0.044715 x^3)))$. Only `approximate="tanh"` is supported in Phase 04.
- **Softmax / LogSoftmax:** max-shifted along `axis` to prevent overflow/underflow with extreme logits ($\pm 1000$).

---

## 4. XOR Learning Result (`examples/xor_network.py`)

- **Seed:** `42`
- **Architecture:** `Linear(2, 8) -> Tanh -> Linear(8, 1) -> Sigmoid`
- **Training:** `1500` iterations, manual gradient descent (`lr=1.0`), Tensor MSE loss (`float64`)
- **Initial loss:** `0.250765`
- **Final loss:** `0.000323`
- **Predictions:** `[0.0158, 0.9812, 0.982, 0.019]`
- **Accuracy:** `100.0%`

---

## 5. Benchmarks (`benchmarks/bench_neural_network.py`)

- **Hardware:** `AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD` (`Windows-11-10.0.26300-SP0`)
- **Software:** Python `3.13.17`, NumPy `2.5.5`, TENSORIX `0.4.0.dev0`
- **Config:** `batch=64`, `dims=[256, 512, 512, 10]`, `dtype=float32`, `reps=40`, `399,370` parameters

| Measurement | Time |
| --- | ---: |
| Forward (`no_grad`) | `2.7952 ms` |
| Forward (with grad) | `6.0962 ms` |
| Backward | `6.0020 ms` |

---

## 6. Known Limitations & Deferred Work

- CPU-only (`device="cpu"`).
- No formal loss functions (`tensorix.losses`), optimizers (`tensorix.optim`), CNNs, Dropout, BatchNorm, training workers, pickle/file serialization, backend API, or frontend yet.
- No remote repository, commit, or push created.
