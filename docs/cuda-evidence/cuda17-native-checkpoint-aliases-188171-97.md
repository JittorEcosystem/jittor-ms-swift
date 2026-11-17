# CUDA17 native checkpoint parameter identity · 188171.97

**Validation passed / 验证通过** for the bounded original CUDA node. This is supplemental result 47; the formal baseline remains **41/151**.

| Evidence | Verified result |
| --- | --- |
| Slurm | `188171.97`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0`, elapsed 00:00:16 |
| Source | Isolated Jittor/compat `7e53de62178abddc6f3fac0bde04a6a820baff67`; 24 frozen source/install entries verified |
| Original node | `compat/tests/torch/test_checkpoint_native_module.py::TestCheckpointNativeModuleCUDA::test_copying_load_preserves_native_parameters_and_aliases` |
| Strict test | Public `set_model_state_dict` preserves native parameter objects and CUDA pointers; alias and snapshot values, bias, and exact native gradients verified |
| JUnit | 1 passed, 0 failed, 0 errors, 0 skipped; pytest and runner exit 0 |
| Runtime | Process-wide backend fallback 0 before and after; mapped CUDA core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8` |
| Cache | 7,963 baseline entries; 8 same-key incremental JIT files added, one lock changed, no removed or unexpected files; core unchanged |
| Integrity | Six raw files independently verified by SHA-256; terminal receipt SHA-256 `91439e198ac1c58dc85c5b09a798301acf9ef8aeb2efead6a4ac90d5e68a7405` |

Raw evidence: `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/T04-CUDA17-NATIVE-CHECKPOINT-ALIASES-20261117/v1/runs/188171-97`. Scope excludes file serialization, fresh-process reload, optimizer resume, distributed FSDP2 checkpoint, full Qwen2/Swift training, merged 140ad source, and full formal 151 acceptance. No implementation source changed, so no personal CUDA code push was needed.
