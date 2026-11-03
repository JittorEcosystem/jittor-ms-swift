# CUDA-01: fixed FULL SFT protocol validation

[简体中文](CUDA-01.md)

The fixed protocol passed on 2026-11-03 and awaits coordinator review. This record does not change the support matrix.

Measured integration: `08f2f16bd9859d438d79567e0bf51ecc20c76251`; remote main was verified as `01c549c6adc342a7a516b8a9395da4ddd457148c`. Jittor/compat use genuine VCS installations at `0a23c2410cf3571e15200466b4caf4019f90d8cf`, with PEP610 and complete RECORD validation. Swift 4.5.2 is pinned to `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. Oracle and candidate environments are independent; the candidate's genuine CPU Torch distribution supplies metadata and headers while Jittor executes CUDA.

The unchanged `tools/run_training_protocol.py --device cuda` ran tiny Llama FP32 FULL SFT: hidden=32, intermediate=64, one layer, four attention heads, two KV heads, vocabulary=64; all 12 parameters (13,408 elements) trainable; seeds 0/7/19, three SGD updates each, learning rate 0.001, batch=1, accumulation=1. TF32 and cuDNN benchmark were disabled. Original tolerances remained `atol=0.002, rtol=0.01`.

| Seed | Compared fields | Maximum absolute error | Maximum scaled relative error |
|---|---:|---:|---:|
| 0 | 94 | 1.7881393433e-7 | 4.2468336741e-8 |
| 7 | 94 | 4.7683715820e-7 | 1.1462491233e-7 |
| 19 | 94 | 4.7683715820e-7 | 1.1470658915e-7 |

Identical initial weights, stepwise logits/loss, every parameter gradient, embedding intermediate gradient, parameter trajectories, None/zero/NaN/Inf masks, actual CUDA residency, zero fallback and fixed-weight input perturbations passed. Integer input gradients are inapplicable.

Training job `150407`: s1, cscg-qh04, RTX 4090, one GPU/four CPUs/32 GiB, 55-minute limit; COMPLETED 0:0 in 13:59, original test `1 passed in 836.32s`. Collection job `150426` invoked the unchanged `compare_pair` on the same node and completed 0:0 in seven seconds. First-JIT permission was released after the candidate's real three updates; all GPU reservations were released after completion.

Remote evidence: `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-01/output/protocol-150407/`. Independent environments remain available for receipt revalidation. The outer workspace copy at `artifacts/cuda-adaptation-board/evidence/CUDA-01/` contains all six JSON/NPZ results, checkpoint, datasets, Trainer logs, scripts and per-field comparisons.

- `protocol-150407.tar.gz` SHA256: `c68765d854bb495f8cf1530627471e0f36fbeb901c7036ef4992c1edd91098b3`
- `CUDA-01-comparison.json` SHA256: `82bb6621d3d708ece1eee3fb115acd8eb212b217910be1a2cb0dc52c14c1418b`

Scope is bounded L2 and three-update L3 loss/parameter trajectories for this tiny Llama FULL SFT configuration. SGD has no momentum state. Checkpoint recovery, performance, large-model BF16, all official FULL configurations and whole-library support are unverified.

Delivery checks: all 157 pure host contract tests passed on the unchanged measured code under genuine Python 3.11 in Slurm job `150429` (15.15 seconds). Local wheel/sdist builds and `tools/check_package.py` boundaries passed. The local environment named `host311` was actually Python 3.12; its initial host run had one provisioning prerequisite failure. That log is retained and no version guard was changed.
