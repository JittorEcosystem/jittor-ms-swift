# Bounded CUDA17 optimizer FQN checkpoint continuation — 188171.112

Status: **Validation passed / 验证通过** for one exact original CUDA node. Formal acceptance remains **41/151**; this is supplemental bounded result 54.

- Node: `compat/tests/torch/test_optimizer_checkpoint_state.py::TestOptimizerCheckpoint::test_optimizer_fqns_and_combined_resume`.
- Slurm `188171.112` on `cscg-qh13`: 1 GPU, `COMPLETED 0:0`, 17 seconds; pool PID 1017765.
- Original JUnit: 1 passed, 0 failed, 0 errors, 0 skipped; exit 0. Process-wide fallback before/after/delta: 0/0/0.
- Original assertions retained: public checkpoint get/set state dict with weight and bias FQNs and two AdamW parameter groups; first update, model and optimizer snapshot, second expected update, restore and repeat second update; recursive saved/restored/final state equality, tensor atol 2e-6 and rtol 2e-5, resumed loss equal to six decimal places, CUDA parameters preserved.
- Source: isolated CUDA17 commit `7e53de62178abddc6f3fac0bde04a6a820baff67`; mapped Jittor core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8`.
- Cache: 8079 baseline entries, 12 new same-key JIT files across 3 stems, no removals or unexpected files, one native lock changed, mapped core unchanged. This was an actual incremental compile during the step.
- Raw terminal receipt: `workers/fsdp/messages/outbox/T04-cuda17-optim-fqn-resume-v1-step-188171-112-terminal-20261117.json`, SHA-256 `d3784ce5bf3d4c1dfbd1f7a3a623e1b9ba0e0f71c686e2e52767b2e666961303`. Six raw files in `tasks/T04-CUDA17-OPTIM-FQN-RESUME-20261117/v1/runs/188171-112` were independently hash checked.

Scope: isolated original CUDA17 node with synthetic Linear(3,2) and sample. It does not establish fresh-process or disk checkpoint bytes, Swift trainer resume, other optimizer order, CPU offload, multi-optimizer scenarios, merged140ad source, or full formal 151-item acceptance. No implementation source changed, so no personal code push is claimed.
