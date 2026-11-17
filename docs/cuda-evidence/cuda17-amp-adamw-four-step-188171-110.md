# Bounded CUDA17 AMP four-step AdamW training — 188171.110

Status: **Validation passed / 验证通过** for one exact original CUDA node. Formal acceptance remains **41/151**; this is supplemental bounded result 53.

- Node: `compat/tests/torch/test_torch_amp_training_loop.py::TestTorchAmpTrainingLoopCUDA::test_the_amp_loop_trains_like_the_float32_loop`.
- Slurm `188171.110` on `cscg-qh13`: 1 GPU, `COMPLETED 0:0`, 1 minute 45 seconds; pool PID 955204.
- Original JUnit: 1 passed, 0 failed, 0 errors, 0 skipped; exit 0. Process-wide fallback before/after/delta: 0/0/0.
- Original assertions retained: deterministic synthetic Linear(64,256)-GELU-Linear(256,16), batch 32; FP32 reference and CUDA FP16/BF16 autocast; four AdamW steps per dtype, with FP16 GradScaler; finite losses and gradient sums; final loss below 95% of first; loss relative tolerance 1e-2 and final parameter absolute tolerance 2e-2 versus FP32.
- Source: isolated CUDA17 commit `7e53de62178abddc6f3fac0bde04a6a820baff67`; mapped Jittor core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8`.
- Cache: 7975 baseline entries, 104 new same-key JIT files across 26 stems, no removals or unexpected files, one native lock changed, mapped core unchanged. This was an actual incremental compile during the step.
- Raw terminal receipt: `workers/fsdp/messages/outbox/T04-cuda17-amp-adamw-loop-v1-step-188171-110-terminal-20261117.json`, SHA-256 `c759d2685bbb0ac417506de579dad22aef45327d5707e63a963be492725f6fec`. Six raw files in `tasks/T04-CUDA17-AMP-TRAIN-LOOP-20261117/v1/runs/188171-110` were independently hash checked.

Scope: isolated original CUDA17 node with synthetic model and batch. It does not establish Swift trainer or real-model training, checkpoint serialization, CPU half precision, other shapes/dtypes/seeds, merged140ad source, or the full formal 151-item acceptance. No implementation source changed, so no personal code push is claimed.
