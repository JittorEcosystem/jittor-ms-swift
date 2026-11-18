# Bounded CUDA17 flattened optimizer checkpoint — 188171.116

Status: **Validation passed / 验证通过** for one exact original CUDA node. Formal acceptance remains **41/151**; this is supplemental bounded result 56.

- Node: `compat/tests/torch/test_optimizer_checkpoint_state.py::TestOptimizerCheckpoint::test_multiple_optimizers_and_flatten_cpu_offload`.
- Slurm `188171.116` on `cscg-qh13`: 1 GPU, `COMPLETED 0:0`, 11 seconds; pool PID 2408970.
- Original JUnit: 1 passed, 0 failed, 0 errors, 0 skipped; exit 0. Process-wide fallback before/after/delta: 0/0/0.
- Original assertions retained: CUDA Linear(3,2) and AdamW flattened optimizer state with CPU offload; flattened state and parameter-group keys; second update and recursive saved/restored state comparison at original `atol=2e-6, rtol=2e-5`; two independent SGD optimizers with distinct weight/bias state and parameter groups.
- Source: isolated CUDA17 commit `7e53de62178abddc6f3fac0bde04a6a820baff67`; mapped Jittor core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8`.
- Cache: 8091 baseline entries, no new JIT files or removed/unexpected entries, only native lock metadata changed, mapped core unchanged; no cold compiler write.
- Raw terminal receipt: `workers/fsdp/messages/outbox/T04-cuda17-optim-flat-multi-v1-step-188171-116-terminal-20261118.json`, SHA-256 `4928131c0dcf30664c34c097c18b4727615181115379a16bf9c2f57e78402f5b`. Six raw files in `tasks/T04-CUDA17-OPTIM-FLAT-MULTI-20261117/v1/runs/188171-116` were independently hash checked.

Scope: isolated original CUDA17 node with synthetic model and sample. It does not establish fresh-process disk checkpoint bytes, Swift trainer resume, full model CPU offload and strict partial load covered separately by 188171.115, merged140ad source, or full formal 151-item acceptance. No implementation source changed, so no personal code push is claimed.
