# TENSORIX Numerical Correctness Verification

All differentiable operations in TENSORIX v0.11.0.dev0 are verified via independent analytical formulas and central finite differences in `float64` (`tensorix.autograd.gradcheck`):

- **Elementwise arithmetic & unary math:** `add`, `sub`, `mul`, `true_div`, `pow`, `neg`, `pos`, `abs`, `exp`, `log`, `sqrt`, `sin`, `cos`, `tanh` — verified in `tests/unit/test_autograd.py` and `tests/unit/test_autograd_acceptance.py`.
- **Linear algebra:** `matmul` (1-D, 2-D, batched N-D with broadcasting) and `dot` (0-D, 1-D, 2-D, N-D) — verified via `gradcheck`.
- **Reductions:** `sum`, `mean`, `min`, `max`, `var`, `std` (multi-axis, `keepdims`, `ddof`, equal-split tie-breaking for `min`/`max`) — verified via `gradcheck`.
- **Shape, combine & indexing:** `reshape`, `flatten`, `squeeze`, `unsqueeze`, `transpose`, `permute`, `concatenate`, `stack`, `split`, integer/slice/bool/repeated advanced indexing (`np.add.at`) — verified via `gradcheck` and external mutation checks.
- **Neural network layers:** `Linear`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `GELU`, `Softmax`, `LogSoftmax`, `Conv2d` (including forced single-sample chunking), `MaxPool2d` (row-major first-index ties), `AvgPool2d`, `AdaptiveAvgPool2d`, `BatchNorm1d`, `BatchNorm2d`, `LayerNorm`, `Dropout`, `Dropout2d`.
- **Losses & Optimizers:** `MSELoss`, `L1Loss`, `HuberLoss`, `BCELoss`, `BCEWithLogitsLoss`, `NLLLoss`, `CrossEntropyLoss` (extreme logits `±1000` verified finite & sum-to-zero grads); multi-step NumPy reference checks for `SGD`, `Adam`, `AdamW`, `RMSprop`, `Adagrad`, and gradient clipping.
- **Deterministic checkpoint resume:** Verified exact parity (`rtol=1e-12, atol=1e-12`) between uninterrupted training and resumed training including `Dropout`, `BatchNorm`, optimizer, scheduler, RNG, and DataLoader state.
