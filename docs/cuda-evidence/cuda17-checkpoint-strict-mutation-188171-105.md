# Bounded CUDA17 native checkpoint failure atomicity — 188171.105

Status: **Validation passed / 验证通过** for one exact original CUDA node. Formal acceptance remains **41/151**; this is supplemental bounded result 50.

- Node: `compat/tests/torch/test_checkpoint_native_module.py::TestCheckpointNativeModuleCUDA::test_strict_and_shape_failures_precede_mutation`.
- Slurm `188171.105` on `cscg-qh13`: 1 GPU, 8 CPU, 32 GB, `COMPLETED 0:0`, 10 seconds; pool PID 811823.
- Original JUnit: 1 passed, 0 failed, 0 error, 0 skipped; exit 0. Process-wide fallback before/after/delta: 0/0/0.
- Strict behavior: missing key, unexpected key, and size mismatch each fail before changing CUDA model weight [1,2] or bias [3]. Non-strict partial load reports missing/extra keys, changes weight to [8,9], and preserves bias [3].
- Complete CUDA17 cache: 7971 baseline entries; no new JIT or core writes; mapped core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8` unchanged. Only existing `jittor.lock` metadata changed.
- Raw terminal receipt: `workers/fsdp/messages/outbox/T04-checkpoint-strict-mutation-v1-step-188171-105-terminal-20261117.json`, SHA-256 `8c4b2141fc1ab8483c728705d1c975475ab0dae0079cf6577bff8a2bdba69587`. Six raw files in `tasks/T04-CUDA17-CHECKPOINT-STRICT-MUTATION-20261117/v1/runs/188171-105` were independently hash checked.

Scope: isolated CUDA17 source and a synthetic mini-module. It does not establish file serialization, fresh-process reload, optimizer or distributed checkpoint resume, other models/devices/dtypes, or merged140ad source. The previously accepted successful alias load in .97 is distinct. No implementation source changed, so no personal code push is claimed.
