# Bounded CUDA17 GradScaler zero-scale result — 188171.106

Status: **Validation passed / 验证通过** for one exact original CUDA node. Formal acceptance remains **41/151**; this is supplemental bounded result 51.

- Node: `compat/tests/torch/test_torch_amp_boundaries.py::TestAmpBoundariesCUDA::test_zero_scale_uses_ieee_reciprocal_and_checks_incoming_gradients`.
- Slurm `188171.106` on `cscg-qh13`: 1 GPU, `COMPLETED 0:0`, 11 seconds; pool PID 856331.
- Original JUnit: 1 passed, 0 failed, 0 errors, 0 skipped; exit 0. Process-wide backend fallback before/after/delta: 0/0/0.
- Original assertions: initial scale 0 and zero incoming FP32 gradient; IEEE reciprocal during unscale yields NaN gradient; SGD step makes the CUDA parameter NaN; scale remains exactly 0.
- Cache: 7971 baseline entries; four new files for one incremental JIT signature within the same frozen operative key, individually hash verified. No out-of-key writes; mapped core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8` unchanged. This step used one actual cold-capable slot while compiling.
- Raw terminal receipt: `workers/fsdp/messages/outbox/T04-gradscaler-zero-scale-v1-step-188171-106-terminal-20261117.json`, SHA-256 `d3aadf4ebf8d18a62762acaa4696690f0af4ecaf5ec53c3ef4fb92652c05647f`. Six raw files in `tasks/T04-GRADSCALER-ZERO-SCALE-CUDA-20261117/v1/runs/188171-106` were independently hash checked.

Scope: isolated CUDA17 source and synthetic scalar sample. This does not establish nonzero scales, FP16/BF16 model training, Swift trainer, checkpoint or optimizer resume, merged140ad source, or other devices/shapes. Prior dual-optimizer .73 and FP64 .96 results are distinct. No implementation source changed, so no personal code push is claimed.
