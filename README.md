# TENSORIX

![CI](https://github.com/cgupta21/tensorix/actions/workflows/ci.yml/badge.svg)
![Version](https://img.shields.io/badge/version-1.0.0-9181FF)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-42DFC5)
![License](https://img.shields.io/badge/license-MIT-blue)

**CPU-based machine learning framework built from scratch using Python and NumPy, featuring custom autograd, neural networks, CNNs, and an interactive visual laboratory.**

All ML abstractions — tensors, dynamic computational graphs, reverse-mode automatic differentiation, neural network layers, optimizers, losses, metrics, safe JSON+NPZ serialization, and the training engine — are implemented independently without PyTorch, TensorFlow, or scikit-learn. **NumPy is the sole core SDK runtime dependency.**

<p align="center">
  <img src="docs/screenshots/desktop-overview.png" alt="TENSORIX Overview Laboratory" width="49%" />
  <img src="docs/screenshots/desktop-training-lab.png" alt="TENSORIX Training Laboratory" width="49%" />
</p>

<p align="center">
  <img src="docs/screenshots/desktop-autograd-graph.png" alt="TENSORIX Autograd Visualizer" width="49%" />
  <img src="docs/screenshots/desktop-cnn-visualizer.png" alt="TENSORIX CNN Visualizer" width="49%" />
</p>

---

## Architecture

```mermaid
flowchart LR
    UI["React + TypeScript Lab<br/>(12 Workspaces, ECharts, React Flow)"] -->|Same-origin REST & SSE| API["FastAPI Backend<br/>(Auth, Host/Origin, SQLite)"]
    API -->|Bounded Subprocess| Worker["Isolated Training Worker"]
    Worker --> Train["Trainer, Callbacks & Schedulers"]
    Train --> NN["NN Modules, CNNs, Norm & Dropout"]
    NN --> AG["Reverse-Mode Autograd Engine<br/>(Iterative DFS, Defensive Copies)"]
    AG --> Core["Tensor Engine (NumPy CPU-only)"]
    API --> IO["Safe Serialization<br/>(JSON + NPZ, allow_pickle=False)"]
```

---

## Quick Start

### Python SDK (NumPy only)

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
python -m pip install tensorix-1.0.0-py3-none-any.whl
```

```python
import tensorix as tx
from tensorix import losses, nn, optim

model = nn.Sequential(
    nn.Linear(2, 8),
    nn.Tanh(),
    nn.Linear(8, 2),
)
opt = optim.Adam(model.parameters(), lr=0.05)
criterion = losses.CrossEntropyLoss()

x = tx.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=tx.FLOAT32)
y = tx.tensor([0, 1, 1, 0], dtype=tx.INT64)

for _ in range(100):
    opt.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    opt.step()
```

### Docker (Full Stack: FastAPI + Built React Lab)

```bash
export TENSORIX_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker compose up --build
# Open http://127.0.0.1:8000 (loopback-only by default)
```

---

## 12 Visual Workspaces

| # | Workspace | Capability |
| --- | --- | --- |
| 1 | **Overview** | Engine status, recent experiments, and training activity |
| 2 | **Model Builder** | Interactive layer graph, configuration editor, shape inference, parameter count |
| 3 | **Dataset Manager** | Bounded numeric dataset imports, inspection, and sample previews |
| 4 | **Training Laboratory** | Training config, start/cancel controls, live SSE loss/accuracy charts |
| 5 | **Evaluation** | Predictions, precision/recall/F1, and confusion matrices |
| 6 | **Autograd Visualizer** | Bounded computational graph inspection with forward values and gradients |
| 7 | **Tensor Playground** | Tensor creation, arithmetic, broadcasting, reductions, and matrix ops |
| 8 | **CNN Visualizer** | Kernel inspection, feature maps, and pooling outputs |
| 9 | **Optimizer Laboratory** | Run and compare SGD, Adam, AdamW, RMSprop, and Adagrad |
| 10 | **Experiment Manager** | Persistent SQLite experiment history and side-by-side comparison |
| 11 | **Model Registry** | Saved models, live inference, and artifact downloads |
| 12 | **Settings** | Connection status, in-memory bearer auth, and engine capabilities |

---

## Verified MNIST Benchmark Results

Official MD5-verified MNIST IDX dataset (`54,000` train / `6,000` validation / `10,000` held-out test, CPU-only, pure NumPy):

| Model | Parameters | Epochs | Batch | LR | Train Time | Official Test Acc | Macro F1 | Reload Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dense MLP** (`784→256→128→10`) | `235,146` | `6` | `128` | `0.003` | `23.30 s` | **`98.35%`** | `0.9834` | `0.000e+00` |
| **CNN** (`Conv(1→8)→Pool→Conv(8→16)→Pool→Linear`) | `9,098` | `6` | `128` | `0.005` | `115.47 s` | **`98.84%`** | `0.9883` | `0.000e+00` |

See [MNIST Benchmark Report](docs/MNIST-BENCHMARK.md) for checksums, validation curves, and confusion matrices.

---

## Performance Benchmarks

Measured on `AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD` (`Windows-11-10.0.26300-SP0`), Python `3.13.17`, NumPy `2.5.5`:

| Benchmark | Configuration | Result | Peak / Delta Memory |
| --- | --- | ---: | ---: |
| Graph leak check | 200 iters (after 100 warmup), `64×64` matmul+tanh+mean | RSS `33.53→34.26 MiB` (`+0.73 MiB`) | `tracemalloc +0.05 KiB` (`298.98 KiB` peak) |
| Dense MLP training | `64→128→10`, 512 samples, 5 ep, `float32` | `29,635.6 samples/s` | `0.89 MiB` |
| CNN training | `1→8→pool→gap→10`, 128 `28×28` imgs, 3 ep | `3,982.5 imgs/s` | `6.79 MiB` |
| Conv2d | `(16, 3, 28, 28)`, `3→8`, `k=3`, `p=1` | fwd `0.716 ms`, bwd `1.701 ms` | `im2col_est = 1,323.0 KiB` |

Full details: [Performance Benchmarks](docs/PERFORMANCE-BENCHMARKS.md).

---

## Security Boundaries & Known Limitations

- **Loopback-only by default:** Backend binds to `127.0.0.1:8000` with strict `Host`/`Origin` validation and disabled wildcard CORS.
- **Bearer authentication:** All non-health endpoints require `Authorization: Bearer <token>` (compared via `hmac.compare_digest`; never persisted in `localStorage`, URLs, or logs).
- **Safe deserialization:** JSON + NPZ with `allow_pickle=False`, uncompressed archive size limits, and path-traversal member rejection before `np.load`. No `pickle`, `eval`, `exec`, or dynamic imports.
- **Resource bounds:** Request body (`5 MiB`), dataset rows (`10,000`), features (`1,024`), epochs (`500`), batch size (`1,024`), parameters (`5,000,000`), artifacts (`128 MiB`), concurrent jobs (`1`), queue depth (`8`), SSE buffer (`500` events).
- **Container hardening:** Non-root UID `10001`, `no-new-privileges:true`, persistent volume, healthcheck, graceful `SIGTERM` shutdown.
- **Known limitation (CPU-only):** v1.0.0 targets CPU execution on NumPy; GPU acceleration is out of scope.
- **Documented frontend advisory exception:** `echarts <6.1.0` (`GHSA-fgmj-fm8m-jvvx`, moderate XSS) affects only the plural `LinesChart` series with unset `tooltip.formatter`. TENSORIX registers only `LineChart` (singular) and `HeatmapChart` with `CanvasRenderer`, so the vulnerable code path is not bundled. Planned major upgrade to `echarts@6.1.0+`.

---

## Documentation

- [Architecture](docs/ARCHITECTURE.md) | [Development Roadmap](docs/DEVELOPMENT-ROADMAP.md)
- [Numerical Correctness](docs/NUMERICAL-CORRECTNESS.md) | [MNIST Benchmark](docs/MNIST-BENCHMARK.md) | [Performance Benchmarks](docs/PERFORMANCE-BENCHMARKS.md)
- [API Contracts](docs/API-CONTRACTS.md) | [Backend Architecture](docs/BACKEND-ARCHITECTURE.md) | [Security Threat Model](docs/SECURITY-THREAT-MODEL.md)
- [Frontend Architecture](docs/FRONTEND-ARCHITECTURE.md) | [UI Design System](docs/UI-DESIGN-SYSTEM.md)
- Phase Reports: [01](docs/PHASE-01-REPORT.md) · [02](docs/PHASE-02-REPORT.md) · [03](docs/PHASE-03-REPORT.md) · [04](docs/PHASE-04-REPORT.md) · [05](docs/PHASE-05-REPORT.md) · [06](docs/PHASE-06-REPORT.md) · [07](docs/PHASE-07-REPORT.md) · [08](docs/PHASE-08-REPORT.md) · [09](docs/PHASE-09-REPORT.md) · [10](docs/PHASE-10-REPORT.md) · [10A](docs/PHASE-10A-REPORT.md) · [10B](docs/PHASE-10B-REPORT.md) · [11](docs/PHASE-11-REPORT.md) · [11A](docs/PHASE-11A-REPORT.md) · [12A](docs/PHASE-12A-REPORT.md) · [12B](docs/PHASE-12B-REPORT.md) · [12C](docs/PHASE-12C-FINAL-RELEASE-REPORT.md)

## License

MIT License — see [LICENSE](LICENSE).
