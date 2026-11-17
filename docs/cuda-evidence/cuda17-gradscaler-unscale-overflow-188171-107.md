# Bounded CUDA17 GradScaler unscale overflow — 188171.107

Status: **Validation passed / 验证通过** for one exact original CUDA node. Formal acceptance remains **41/151**; this is supplemental bounded result 52.

- Node: `compat/tests/torch/test_torch_amp_boundaries.py::TestAmpBoundariesCUDA::test_unscale_overflow_does_not_reclassify_a_finite_gradient`.
- Slurm `188171.107` on `cscg-qh13`: 1 GPU, `COMPLETED 0:0`, 9 seconds; pool PID 894126.
- Original JUnit: 1 passed, 0 failed, 0 errors, 0 skipped; exit 0. Process-wide fallback before/after/delta: 0/0/0.
- Original assertions retained: finite incoming FP32 gradient `1e38`, initial scale `1e-10`; unscale overflow does not reclassify the incoming gradient; SGD parameter becomes negative infinity and GradScaler scale grows under the original numerical check.
- Cache: 7975 baseline entries, zero new JIT entries, mapped core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8` unchanged; only existing `jittor.lock` metadata changed.
- Raw terminal receipt: `workers/fsdp/messages/outbox/T04-gradscaler-unscale-overflow-v1-step-188171-107-terminal-20261117.json`, SHA-256 `c2bfe9492bdd8ce006c7d5d7c300958c3ef09f4ad7a37c43e6235b0fe6348ca6`. Six raw files in `tasks/T04-GRADSCALER-UNSCALE-OVERFLOW-CUDA-20261117/v1/runs/188171-107` were independently hash checked.

Scope: isolated CUDA17 source and synthetic scalar sample. This does not establish full model training, Swift trainer, serialization, other scales/gradients/devices/shapes, or merged140ad source. The zero-scale .106, dual-optimizer .73 and FP64 .96 results are distinct. No implementation source changed, so no personal code push is claimed.
