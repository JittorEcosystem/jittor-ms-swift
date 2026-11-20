# Interactive app: bounded local CUDA loopback

This page records one selected result for [`examples/app`](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/app). It does not certify the original recipe or the repository's current default dependency set.

| Check | Observed result |
|---|---|
| Configuration | Local Qwen2-0.5B causal language model; one NVIDIA CUDA GPU; Swift 4.5.2 at ff512877; task-local Jittor/compat 2.0.2 runtime. Effective precision has not been published from the original run. |
| L1 — CUDA execution | Passed for this configuration. The local service reported CUDA execution and zero measured fallback. |
| L2 — independent numerical reference | **Pending.** The response was nonempty, but no independent native PyTorch numerical comparison was established. |
| L3 — training state | Not applicable to this inference-only app check. |
| L4 — public workflow | Passed for this configuration: the public `swift app --base_url` entry connected Gradio to a local HTTP streaming service, submitted one prompt and returned a nonempty incremental response. The generation cap was eight new tokens. |

The task-scoped `test_swift_app_local::test_swift_app_loopback_chat` completed with one passed test, zero failures and zero skips; process exit was zero. The test runner, local asset, original machine-specific command and raw logs remain outside this public repository. The public entry point and flags are reported here to describe the exercised workflow, not as a complete portable reproduction command.

A separate Qwen2.5 app attempt failed before the service started. Its rejected follow-up execution requests remain rejected. This result does not cover that model, external ingress, multiple users, model quality, other backends or full formal-task acceptance.
