# CUDA17 BF16 autocast with an FP16 operand · 188171.94

**Validation passed / 验证通过** for the bounded original CUDA node. This is supplemental result 44; the formal baseline remains **41/151**.

| Evidence | Verified result |
| --- | --- |
| Slurm | `188171.94`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0`, elapsed 00:00:12 |
| Source | Isolated Jittor/compat `7e53de62178abddc6f3fac0bde04a6a820baff67`; 22 frozen source/install entries verified |
| Original node | `compat/tests/torch/test_torch_amp_boundaries.py::TestAmpBoundariesCUDA::test_bfloat16_request_overrides_a_float16_operand` |
| Strict test | Synthetic 2×2 FP32 CUDA input with FP16 identity weight under BF16 autocast; original output CUDA/BF16 checks and exact value 99840 for all four elements |
| JUnit | 1 passed, 0 failed, 0 errors, 0 skipped; pytest and runner exit 0 |
| Runtime | Backend fallback 0 before and after; mapped CUDA core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8` |
| Cache | 7,939 baseline entries; four same-key incremental JIT files added, one `jittor.lock` changed, no removed or unexpected files; core unchanged |
| Integrity | Six raw files independently verified by SHA-256; terminal receipt SHA-256 `1a9acd2946f0594583ca50bc76b10b948e8281642b5aae792218ae98194152b5` |

Raw evidence: `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/T04-BF16-OVERRIDE-FP16-20261117/v1/runs/188171-94`. This result does not cover backward gradients, optimizer updates, a full Qwen2 model, Swift trainer, checkpoint serialization, an FP16 autocast request, merged 140ad source, other shapes or GPUs, or full formal 151 acceptance. No Jittor/Swift source file changed, so no personal CUDA code push was needed.
