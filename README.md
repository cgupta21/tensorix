# TENSORIX

TENSORIX is a CPU-first deep learning framework engineered from scratch on top of NumPy.
All ML abstractions—tensors, dynamic computational graphs, reverse-mode automatic differentiation,
neural network modules, optimizers, losses, metrics, and serialization—are designed and implemented
independently without relying on PyTorch, TensorFlow, or scikit-learn.

> **Current status:** Phase 11A — Final Acceptance & Security Closure (`0.11.0.dev0`)

## Scope for v1.0.0

- **Backend:** NumPy (CPU-only)
- **Python:** 3.12 or 3.13
- **Runtime dependencies:** NumPy only

## Project Layout

```text
TENSORIX/
├── tensorix/
│   ├── __init__.py
│   ├── config.py
│   ├── dtypes.py
│   ├── exceptions.py
│   ├── py.typed
│   ├── core/            # Tensor engine (implemented in Phase 02)
│   ├── autograd/        # Dynamic graph & reverse-mode AD (implemented in Phase 03)
│   ├── nn/              # Module & parameter system (implemented in Phase 04)
│   ├── optim/           # Optimizers & schedulers (implemented in Phase 05)
│   ├── losses/          # Loss functions (implemented in Phase 05)
│   ├── data/            # Datasets & dataloaders (implemented in Phase 06)
│   ├── training/        # Training loop abstractions (implemented in Phase 06)
│   ├── metrics/         # Evaluation metrics (implemented in Phase 06)
│   ├── serialization/   # Model & checkpoint I/O (implemented in Phase 06)
│   └── utils/           # Randomness, logging & helpers
├── tests/
│   ├── unit/
│   └── integration/
├── benchmarks/
├── examples/
├── datasets/
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DEVELOPMENT-ROADMAP.md
│   ├── PHASE-01-REPORT.md
│   ├── PHASE-02-REPORT.md
│   ├── PHASE-03-REPORT.md
│   ├── PHASE-04-REPORT.md
│   ├── PHASE-05-REPORT.md
│   ├── PHASE-06-REPORT.md
│   ├── PHASE-07-REPORT.md
│   └── PHASE-08-REPORT.md
├── LICENSE
├── pyproject.toml
├── requirements-dev.lock.txt
├── .gitignore
├── .editorconfig
└── README.md
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Verification Commands

```powershell
python -m pip check
python -m ruff format --check .
python -m ruff check .
python -m mypy tensorix
python -m pytest -q
python -m pytest --cov=tensorix --cov-report=term-missing
python -m build
git diff --check
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Development Roadmap](docs/DEVELOPMENT-ROADMAP.md)
- [Phase 01 Report](docs/PHASE-01-REPORT.md)
- [Phase 02 Report](docs/PHASE-02-REPORT.md)
- [Phase 03 Report](docs/PHASE-03-REPORT.md)
- [Phase 04 Report](docs/PHASE-04-REPORT.md)
- [Phase 05 Report](docs/PHASE-05-REPORT.md)
- [Phase 06 Report](docs/PHASE-06-REPORT.md)
- [Phase 07 Report](docs/PHASE-07-REPORT.md)
- [Phase 08 Report](docs/PHASE-08-REPORT.md)
- [Phase 09 Report](docs/PHASE-09-REPORT.md)
- [Phase 10 Report](docs/PHASE-10-REPORT.md)
- [Phase 10A Report](docs/PHASE-10A-REPORT.md)
- [Phase 10B Report](docs/PHASE-10B-REPORT.md)
- [Phase 11 Report](docs/PHASE-11-REPORT.md)
- [Phase 11A Report](docs/PHASE-11A-REPORT.md)
- [Numerical Correctness](docs/NUMERICAL-CORRECTNESS.md)
- [MNIST Benchmark](docs/MNIST-BENCHMARK.md)
- [Performance Benchmarks](docs/PERFORMANCE-BENCHMARKS.md)
- [Frontend Architecture](docs/FRONTEND-ARCHITECTURE.md)
- [UI Design System](docs/UI-DESIGN-SYSTEM.md)
- [API Contracts](docs/API-CONTRACTS.md)
- [Backend Architecture](docs/BACKEND-ARCHITECTURE.md)
- [Security Threat Model](docs/SECURITY-THREAT-MODEL.md)
