# CUDA17 activation checkpoint BF16 replay · 188171.100

**Validation passed / 验证通过** for the bounded original CUDA node. This is supplemental result 48; the formal baseline remains **41/151**.

| Evidence | Verified result |
| --- | --- |
| Slurm | `188171.100`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0`, elapsed 00:00:08 |
| Source | Isolated Jittor/compat `7e53de62178abddc6f3fac0bde04a6a820baff67`; 24 frozen source/install entries verified |
| Original node | `compat/tests/torch/test_activation_checkpoint.py::test_autocast_dtype_and_gradients_replay` |
| Strict test | Checkpointed CUDA forward and backward replay both observe BF16 autocast; exact two-call record and exact input/weight gradients verified |
| JUnit | 1 passed, 0 failed, 0 errors, 0 skipped; pytest and runner exit 0 |
| Runtime | Process-wide backend fallback 0 before and after; mapped CUDA core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8` |
| Cache | 7,971 baseline entries; zero new JIT files, only an existing lock changed; core unchanged |
| Integrity | Six raw files independently verified by SHA-256; terminal receipt SHA-256 `a0190970b9387925f53f66358eddc8be5cd95b771f36dcf0bb97d37464768112` |

Raw evidence: `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/T04-CUDA17-ACTIVATION-CHECKPOINT-AMP-20261117/v1/runs/188171-100`. Scope excludes non-reentrant mode, full Qwen2/Swift training, serialization, optimizer resume, other shapes or devices, merged 140ad source, and full formal 151 acceptance. No implementation source changed, so no personal CUDA code push was needed.
