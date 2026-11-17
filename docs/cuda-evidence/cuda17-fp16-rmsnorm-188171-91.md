# CUDA17 FP16 autocast RMSNorm boundary · 188171.91

**Validation passed / 验证通过** for the bounded original CUDA node. This is supplemental result 43; the formal baseline remains **41/151**.

| Evidence | Verified result |
| --- | --- |
| Slurm | `188171.91`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0`, elapsed 00:00:08 |
| Source | Isolated Jittor/compat `7e53de62178abddc6f3fac0bde04a6a820baff67`; 22 frozen source/install entries verified |
| Original node | `compat/tests/torch/test_torch_amp_boundaries.py::TestAmpBoundariesCUDA::test_fp32_rmsnorm_statistics_stay_finite_under_autocast` |
| Strict test | Fixed synthetic 2,048-element FP32 CUDA input under FP16 autocast; original FP32 variance/inverse/output dtype and finite checks, independent NumPy FP32 reference at `rtol=atol=1e-5`, finite input gradient |
| JUnit | 1 passed, 0 failed, 0 errors, 0 skipped; pytest and runner exit 0 |
| Runtime | Backend fallback 0 before and after; mapped CUDA core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8` |
| Cache | 7,939 baseline entries; no new JIT or removed file, only `jittor.lock` changed; core unchanged |
| Integrity | Six raw files independently verified by SHA-256; terminal receipt SHA-256 `8220a727891a361084f5af382d8344a756bc2e80a1798ee97f53516befc567f5` |

Raw evidence: `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/T04-FP16-RMSNORM-20261117/v1/runs/188171-91`. This result does not cover full Qwen2 training, Swift trainer, BF16 autocast, optimizer update, checkpoint serialization, merged 140ad source, other shapes or GPUs, or full formal 151 acceptance. No Jittor/Swift source file changed, so no personal CUDA code push was needed.
