# Distillation sampling: bounded local CUDA result

This page records a selected adapted result related to [`examples/sampler/distill`](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/distill). It does not certify the original Ray/cloud recipe or the repository's current default installed stack.

| Check | Observed result |
|---|---|
| Configuration | Local Qwen2 approximately 0.5B causal language model as teacher; one NVIDIA CUDA GPU; eight adapted local arithmetic rows, two generated candidates per row; MathORM, client sampling engine, no Ray. Swift 4.5.2 at ff512877 and a task-local Jittor/compat 2.0.2 runtime. The teacher service used FP32; effective sampling-side precision is not established by this summary. |
| L1 — CUDA execution | Passed for this configuration. The local `swift deploy` teacher used CUDA, had a nonempty completion, and measured fallback remained zero. Eight output records were written; eight generation and eight ORM events were observed. |
| L2 — independent numerical reference | **Pending.** Output structure and event assertions passed, but no independent native PyTorch numerical comparison or mathematical-answer accuracy check was performed. |
| L3 — training state | Not applicable to this read-only sampling check; it did not train or resume a checkpoint. |
| L4 — public workflow | Bounded pass for the adapted public Swift `SamplingArguments` / `sampling_main` / `DistillSampler` API using a local `swift deploy` teacher. The original Ray/cloud example and its full launcher were not executed. |

The task-scoped pytest run completed with one passed test, zero failures and zero skips; process exit was zero. The original runner, fixture, local model and raw logs remain outside this public repository. The published entry points describe the exercised API, not a complete portable reproduction command.

Earlier failed attempts remain retained privately. The original four-GPU Ray/cloud teacher setup, remote competition_math input, PRM and model answer quality remain unverified. This selected result does not increase the formal whole-task pass count.
