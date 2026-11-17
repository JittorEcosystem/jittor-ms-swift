# CUDA17 FP64 GradScaler finite-check domain · 188171.96

**Validation passed / 验证通过** for the bounded original CUDA node. This is supplemental result 46; the formal baseline remains **41/151**.

| Evidence | Verified result |
| --- | --- |
| Slurm | `188171.96`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0`, elapsed 00:00:22 |
| Source | Isolated Jittor/compat `7e53de62178abddc6f3fac0bde04a6a820baff67`; 22 frozen source/install entries verified |
| Original node | `compat/tests/torch/test_torch_amp_boundaries.py::TestAmpBoundariesCUDA::test_float64_check_domain_matches_each_device` |
| Strict test | Synthetic CUDA FP64 scalar: original unscaled gradient `5e299` within rtol `1e-14`; CUDA parameter remains exactly `1`, GradScaler backs off from `2` to `1` |
| JUnit | 1 passed, 0 failed, 0 errors, 0 skipped; pytest and runner exit 0 |
| Runtime | Backend fallback 0 before and after; mapped CUDA core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8` |
| Cache | 7,943 baseline entries; 20 same-key incremental JIT files added, one `jittor.lock` changed, no removed or unexpected files; core unchanged |
| Integrity | Six raw files independently verified by SHA-256; terminal receipt SHA-256 `0dba4440b8c7c4d5a54a2ea1dd743a5de67e903725d453c5a4be58d42cbaee74` |

Raw evidence: `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/T04-GRADSCALER-FLOAT64-CUDA-20261117/v1/runs/188171-96`. This result does not cover a Swift trainer, full model, checkpoint serialization, BF16 autocast, merged 140ad source, other scales or devices, or full formal 151 acceptance. No Jittor/Swift source file changed, so no personal CUDA code push was needed.
