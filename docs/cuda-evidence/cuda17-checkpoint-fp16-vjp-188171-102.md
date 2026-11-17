# Bounded CUDA17 FP16 checkpoint VJP result — 188171.102

Status: **Validation passed / 验证通过** for the exact original node below. This is one supplemental CUDA result; the formal acceptance baseline remains **41/151**.

- Node: `compat/tests/torch/test_activation_checkpoint.py::test_reentrant_vjp_disables_amp_register_while_preserving_replay_amp`
- Slurm: `188171.102`, `cscg-qh13`, 1 GPU, `COMPLETED 0:0`, 8 seconds; pool PID 754023.
- Original pytest: 1 passed, 0 failed, 0 skipped, exit 0. Process-wide backend fallback before/after/delta: 0/0/0.
- Strict checks preserved: real Jittor CUDA and fallback prohibition; FP16 forward and replay autocast; VJP sees `amp_reg=0` and `auto_mixed_precision_level=0`; checkpoint-origin `retain_graph=[False]`; exact three x gradients and two weight gradients at rtol=0, atol=0.
- Cache: 7971 baseline entries, zero new JIT entries, mapped core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8` unchanged; only existing `jittor.lock` metadata changed.
- Raw receipt: `workers/fsdp/messages/outbox/T04-checkpoint-fp16-vjp-v1-step-188171-102-terminal-20261117.json`, SHA-256 `0ec9c47502f357fc0e27bef4fb4fd21f3b9361fd8436390810688b62cdfdd8b0`. Its six raw files, including JUnit, log, exit, fallback and cache delta, were independently hash checked against the task run directory `tasks/T04-CUDA17-CHECKPOINT-FP16-VJP-20261117/v1/runs/188171-102`.

Scope: isolated CUDA17 source and synthetic tensor sample. This does not establish non-reentrant mode, full Qwen2/Swift training, serialization or optimizer resume, other shapes/dtypes/GPUs, or merged140ad source. No implementation source changed, so no personal code push is claimed.
