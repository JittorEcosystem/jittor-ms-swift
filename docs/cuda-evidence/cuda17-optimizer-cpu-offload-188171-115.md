# Bounded CUDA17 optimizer CPU offload checkpoint — 188171.115

Status: **Validation passed / 验证通过** for one exact original CUDA node. Formal acceptance remains **41/151**; this is supplemental bounded result 55.

- Node: `compat/tests/torch/test_optimizer_checkpoint_state.py::TestOptimizerCheckpoint::test_full_cpu_offload_roundtrip_and_model_strict_option`.
- Slurm `188171.115` on `cscg-qh13`: 1 GPU, `COMPLETED 0:0`, 12 seconds; pool PID 1053751.
- Original JUnit: 1 passed, 0 failed, 0 errors, 0 skipped; exit 0. Process-wide fallback before/after/delta: 0/0/0.
- Original assertions retained: CUDA Linear(3,2) and two-group AdamW full state dict CPU offload; saved model and optimizer tensors on CPU; update, restore and recursive state comparison; non-strict missing bias accepted and strict missing bias raises; original tensor tolerance `atol=2e-6, rtol=2e-5`.
- Source: isolated CUDA17 commit `7e53de62178abddc6f3fac0bde04a6a820baff67`; mapped Jittor core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8`.
- Cache: 8091 baseline entries, no new JIT files or removed/unexpected entries, only native lock metadata changed, mapped core unchanged; no cold compiler write.
- Raw terminal receipt: `workers/fsdp/messages/outbox/T04-cuda17-optim-cpu-offload-v1-step-188171-115-terminal-20261117.json`, SHA-256 `b24c93f34ec4e5543a8bf02aa68edc4fd8be702d26e1bc46d4161a6c94056fe3`. Six raw files in `tasks/T04-CUDA17-OPTIM-CPU-OFFLOAD-20261117/v1/runs/188171-115` were independently hash checked.

Scope: isolated original CUDA17 node with synthetic model and sample. It does not establish fresh-process disk checkpoint bytes, Swift trainer or FSDP2 distributed checkpoint, merged140ad source, or full formal 151-item acceptance. No implementation source changed, so no personal code push is claimed.
