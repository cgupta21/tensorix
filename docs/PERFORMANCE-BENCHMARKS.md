# TENSORIX Performance & Memory Benchmarks (Phase 11)

**Hardware:** `AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD` (`Windows-11-10.0.26300-SP0`)  
**Software:** Python `3.13.17`, NumPy `2.5.5`, TENSORIX `0.11.0.dev0`

## Memory & Graph Release (`benchmarks/bench_phase11_profile.py`)

| Benchmark | Config | Throughput / Delta | Peak Memory |
| --- | --- | ---: | ---: |
| Graph leak check (`tracemalloc`, Phase 11) | 200 iters, `64×64` matmul+tanh+mean | `delta = 0.03 KiB` | `295.80 KiB` |
| Graph leak check (`RSS` vs `tracemalloc`, Phase 11A) | 200 iters (after 100 warmup), `64×64` | RSS `33.53→34.26 MiB` (`+0.73 MiB`) / `tracemalloc +0.05 KiB` | `298.98 KiB` |
| Dense MLP training | `64→128→10`, `512` samples, 5 ep, `float32` | `29,635.6 samples/s` | `0.89 MiB` |
| CNN training | `1→8→pool→gap→10`, `128` `28×28` imgs, 3 ep | `3,982.5 imgs/s` | `6.79 MiB` |

## Cross-Phase Reference Benchmarks

- **Tensor Engine (`512×512`, `float32`):** `creation_zeros` `0.0089 ms`, `elementwise_add` `0.1873 ms`, `matmul` `1.1423 ms`, `reduction_sum` `0.0585 ms` (`0.92x–1.31x` vs direct NumPy).
- **Autograd (`256×256`, `float32`):** fwd `no_grad` `0.2851 ms`, fwd `grad` `0.4375 ms`, bwd `0.9209 ms`, deep graph (`depth=1000`) bwd `3.8602 ms`.
- **Optimizers (`512×512`, `float32`):** `SGD` `1.2280 ms`, `Adagrad` `1.7869 ms`, `RMSprop` `2.1415 ms`, `Adam` `3.1038 ms`, `AdamW` `3.4017 ms`.
- **Conv2d (`(16, 3, 28, 28)`, `3→8`, `k=3`, `p=1`):** fwd `0.716 ms`, bwd `1.701 ms`, `im2col_est = 1323.0 KiB`.
