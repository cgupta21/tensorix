# TENSORIX Real MNIST Benchmark Report (Phase 11)

**Source:** Official Google Cloud CVDF mirror (`https://storage.googleapis.com/cvdf-datasets/mnist/`), MD5-verified, stored locally in `datasets/mnist/` (gitignored).  
**Splits:** `54,000` train / `6,000` validation / official `10,000` held-out test set.  
**Framework:** TENSORIX `0.11.0.dev0` (CPU-only, pure NumPy runtime).

---

## Checksum Verification

| File | Size (bytes) | MD5 | Status |
| --- | ---: | --- | --- |
| `train-images-idx3-ubyte.gz` | `9,912,422` | `f68b3c2dcbeaaa9fbdd348bbdeb94873` | OK |
| `train-labels-idx1-ubyte.gz` | `28,881` | `d53e105ee54ea40749a09fcbcd1e9432` | OK |
| `t10k-images-idx3-ubyte.gz` | `1,648,877` | `9fb629c4189551a2d022fa330f9573f3` | OK |
| `t10k-labels-idx1-ubyte.gz` | `4,542` | `ec29112dd5afa0611ce80d1b7f02629c` | OK |

---

## Summary Results (Official 10,000-image Held-Out Test Set)

| Model | Params | Train Subset | Epochs | Batch | LR | Time | Val Acc | Test Acc | Macro P/R/F1 | Reload Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **Dense MLP** (`784→256→128→10`) | `235,146` | `54,000` | `6` | `128` | `0.003` | `23.30s` | — | **`98.35%`** | `0.9835 / 0.9834 / 0.9834` | `0.000e+00` |
| **CNN (Phase 11 subset)** (`Conv(1→8)→Pool→Conv(8→16)→Pool→Linear`) | `9,098` | `12,000` | `5` | `64` | `0.005` | `24.94s` | — | **`97.23%`** | `0.9725 / 0.9724 / 0.9723` | `0.000e+00` |
| **CNN (Phase 11A full)** (`Conv(1→8)→Pool→Conv(8→16)→Pool→Linear`) | `9,098` | `54,000` | `6` | `128` | `0.005` | `115.47s` | `98.73%` | **`98.84%`** | `0.9884 / 0.9883 / 0.9883` | `0.000e+00` |

*Target comparison:*
- Dense MLP **exceeded** the `95%+` target (`98.35%`, `+3.35%`).
- Full 54,000-image CNN (Phase 11A) **exceeded** the `98%+` target (`98.84%`, `+0.84%`) with only `9,098` parameters.
- *Disclosure:* The official `10,000`-image test set was evaluated during Phase 11 (subset CNN + Dense MLP) and again in Phase 11A (full CNN). Architecture and hyperparameters for the full CNN were chosen using the `6,000`-image validation split only.

Full per-epoch loss curves, learning rates, and `10×10` confusion matrices are saved in `benchmarks/mnist_results.json` and `benchmarks/mnist_cnn_full_results.json`.
