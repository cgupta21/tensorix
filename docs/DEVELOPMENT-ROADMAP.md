# TENSORIX Development Roadmap

> **Target release:** v1.0.0 (CPU-only, NumPy-backed deep learning framework)

## Phase 01 — Project Foundation (`0.1.0.dev0`) — Completed
- Isolated Python 3.12/3.13 `.venv` and Git repository on `main`.
- `pyproject.toml` packaging, strict `mypy`, `ruff`, `pytest`, `coverage`, and `build` configuration.
- Module namespace boundaries (`core`, `autograd`, `nn`, `optim`, `losses`, `data`, `training`, `metrics`, `serialization`, `utils`).
- Exception hierarchy, canonical dtype conventions and promotion rules, immutable configuration manager, deterministic NumPy RNG utilities, and structured logging without import side effects.
- Architecture and roadmap documentation, Phase 01 verification report.

## Phase 02 — Core Tensor Engine (`0.2.0.dev0`) — Completed
- SPDX-compatible MIT `license` metadata and `LICENSE` file (`Copyright (c) 2026 Chandan Kumar Gupta`).
- `Tensor` class wrapping NumPy CPU arrays with explicit copy/read-only view semantics and `__array_priority__ = 1000`.
- Creation routines (`tensor`, `zeros`, `ones`, `empty`, `full`, `*_like`, `eye`, `arange`, `linspace`, `rand`, `randn`, `randint`).
- Vectorized arithmetic, `matmul`/`dot`, comparisons, unary math, reductions, shape ops, combining/splitting, and full indexing.
- NumPy reference parity and Hypothesis property-based tests (99 passing, 95.76% coverage).
- Lightweight CPU benchmark script (`benchmarks/bench_tensor_engine.py`).

## Phase 03 — Dynamic Computational Graph & Reverse-Mode Autograd (`0.3.0.dev0`) — Completed
- Iterative reverse-topological backward engine with context-local `no_grad` / `enable_grad` / `is_grad_enabled`.
- Defensive copies for all node-saved arrays to prevent external mutation during backward.
- Broadcasting reduction and repeated-index accumulation (`np.add.at`).
- Differentiable backward rules for arithmetic, matmul/dot, unary math, reductions, shape ops, combine/split, indexing, and float dtype casting.
- Central finite-difference `gradcheck` in `float64` (113 passing tests, 93.47% coverage).
- Examples (`examples/autograd_basics.py`) and CPU benchmarks (`benchmarks/bench_autograd.py`).

## Phase 04 — Neural Network Module & Parameter System (`0.4.0.dev0`) — Completed
- Targeted autograd acceptance suite (`tests/unit/test_autograd_acceptance.py`).
- `nn.Parameter` with safe identity-preserving `set_data()`, `nn.Module` with automatic registration, cycle detection, shared-parameter deduplication, `train()`/`eval()`, `zero_grad()`, and atomic `state_dict()`/`load_state_dict()`.
- Containers: `Sequential`, `ModuleList`, `ParameterList`.
- Layers: `Linear`, `Flatten`, `Identity`, plus functional & module activations (`ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `GELU`, `Softmax`, `LogSoftmax`).
- Deterministic `nn.init` initializers (`zeros_`, `ones_`, `constant_`, `uniform_`, `normal_`, `xavier_*`, `kaiming_*`).
- XOR learning example (`examples/xor_network.py`) achieving 100.0% accuracy and CPU benchmark (`benchmarks/bench_neural_network.py`).

## Phase 05 — Losses & Optimizers (`0.5.0.dev0`) — Completed
- Functional & class-based losses (`MSELoss`, `L1Loss`, `BCELoss`, `BCEWithLogitsLoss`, `CrossEntropyLoss`, `NLLLoss`, `HuberLoss`) with `none`/`mean`/`sum` reductions.
- `Optimizer` base class with parameter groups, duplicate rejection, `zero_grad()`, and atomic `state_dict()`/`load_state_dict()`.
- Optimizers: `SGD` (momentum, Nesterov, weight decay), `Adam`, `AdamW` (decoupled weight decay), `RMSprop`, `Adagrad`.
- Gradient clipping utilities: `clip_grad_norm_()` and `clip_grad_value_()`.
- Formal XOR example, 5-optimizer comparison, and optimizer step benchmark.

## Phase 06 — Data, Metrics, Training Loop & Serialization (`0.6.0.dev0`) — Completed
- `Dataset`, `TensorDataset`, `Subset`, `random_split`, deterministic epoch-shuffled `DataLoader`, leak-free `Normalizer`/`StandardScaler`, `one_hot`, and local MNIST IDX loader.
- Evaluation metrics (`accuracy`, `mae`, `rmse`).
- LR schedulers (`StepLR`, `ExponentialLR`, `CosineAnnealingLR`).
- Frontend-independent `Trainer` (`fit`, `evaluate`, `predict`), gradient accumulation, non-finite checks, cooperative cancellation, and structured lifecycle callbacks.
- Versioned, pickle-free JSON + NPZ checkpoints (`allow_pickle=False`) with atomic replacement and deterministic epoch-boundary resume.

## Phase 10 — Neural Intelligence Laboratory (`0.10.0.dev0`) — Completed
- React + TypeScript + Vite frontend under `web/` with locally hosted IBM Plex Sans & JetBrains Mono fonts.
- 12 real backend-powered workspaces using React Flow, Apache ECharts, TanStack Query/Table, and authenticated SSE streaming fetch.
- Bounded `/api/v1/lab/*` endpoints for Tensor Playground, Autograd Graph, CNN Visualizer, Optimizer Lab, and Evaluation.

## Phase 09 — Backend API & Experiment Management (`0.9.0.dev0`) — Completed
- Optional FastAPI/Uvicorn/Pydantic backend under `server/` (loopback `127.0.0.1:8000` default).
- Versioned `/api/v1/` REST API, authenticated SSE telemetry with replay, SQLite persistence with restart recovery.
- Isolated spawn-safe subprocess training worker with bounded queue, cooperative cancel, and forced termination.
- Bearer token auth, Host/Origin validation, allowlisted model builder, strict path/size limits.

## Phase 08 — Regularization & Evaluation (`0.8.0.dev0`) — Completed
- Persistent non-trainable buffer registration in `Module` included in `state_dict()` and checkpoints.
- `Dropout`, `Dropout2d`, `BatchNorm1d`, `BatchNorm2d`, `LayerNorm`, `l1_penalty`, and `l2_penalty`.
- `EarlyStopping` callback with defensive best-state restoration (parameters + buffers).
- Dataset-level metrics: `confusion_matrix`, `precision_recall_f1` (`binary`/`micro`/`macro`/`weighted`), `classification_report`, `mse`, `mae`, `rmse`, `r2_score`.
- Safe built-in model serialization (`save_model`/`load_model`, JSON + NPZ, `allow_pickle=False`).

## Phase 07 — Convolutional Neural Networks (`0.7.0.dev0`) — Completed
- Bounded-memory vectorized NCHW `Conv2d` / `conv2d` via `im2col`/`col2im` with full autograd backward rules.
- `MaxPool2d`, `AvgPool2d` (`count_include_pad=True`), and `AdaptiveAvgPool2d` with overlapping-window backward propagation.
- Image/vision helpers (`to_nchw`, `normalize_images`, `inspect_kernels`, `capture_feature_maps`).
- Synthetic image classifier (`100.0%` val accuracy), local MNIST IDX CNN example (pending manual files), and CNN benchmark.
