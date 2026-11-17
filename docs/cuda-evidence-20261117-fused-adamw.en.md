# 2026-11-17 fused AdamW CUDA bounded validation

Status: **bounded validation passed**. This record covers only the fused AdamW primitive in installed Jittor `fa124604ffbca11ec2236b647d0725621d5b1298`. It does not change the formal task count or support matrix.

| Item | Raw result |
| --- | --- |
| Slurm | `188171.44`, cscg-qh13, 1 GPU, `COMPLETED 0:0` |
| Test | `tests/optim/test_fused_adamw_device_contract.py::test_fused_adamw_double_bias_correction_and_physical_writes` |
| Scope | FP32, FP16, BF16; three real CUDA updates per dtype; device pointer and ordinal assertions |
| Result | JUnit 3 passed, 0 failed, 0 skipped; pytest, runner and final gate exited 0; fallback 0→0 |
| Cache | Existing warm root, 1113 entries/1093 files unchanged; only `jittor.lock` content changed |
| Evidence | Terminal receipt SHA-256 `acb14362052e618c4e5fd6c4737f372428a414ee7098e292242b8e91e0ac3866`; JUnit SHA-256 `48a157f169dc02da762637cfb6a5a9ccc5729d67416537961b04943ae727920b` |
| Code delivery | Ordinary fast-forward commit `8dee8f5a95cd1900a8aa64eb4d39e774121ae20b` on `King-Wood-Shen/jittor:cuda`, including the [bounded result record](https://github.com/King-Wood-Shen/jittor/blob/cuda/docs/results/2026-11-17-fused-adamw-fa124-mixed-dtype-cuda.md) |

Delivery packet SHA-256: `264847ecf54b6bbb06a9d4a0730f5d10b61816f803c3eaa265bd7d4a00969f6c`. All 24 raw artifact hashes and the run directory `SHA256SUMS` were checked. The earlier runner failure `188171.42` remains recorded.

Not covered: merged `140ad5c52`, checkpoint/serialization, Swift training, distributed execution, or execution of this repository's current `main`.