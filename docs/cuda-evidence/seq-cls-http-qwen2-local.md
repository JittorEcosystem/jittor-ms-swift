# Sequence classification deployment: bounded CUDA HTTP result

This page records a limited result related to [`examples/deploy/seq_cls`](https://github.com/modelscope/ms-swift/tree/main/examples/deploy/seq_cls). It does not certify the original recipe, other models, or the repository's current default dependency set.

| Check | Observed result |
|---|---|
| Configuration | Local Qwen2 sequence-classification checkpoint; Transformers backend; FP32; two labels; maximum input length 64; one request per batch. |
| L1 — CUDA execution | Passed for this configuration on one NVIDIA RTX 4090. Direct inference and the public Swift HTTP service used CUDA; measured fallback count was zero. |
| L2 — independent numerical reference | **Pending.** The eight HTTP predictions matched direct inference using the same Swift TransformersEngine and checkpoint. This checks HTTP/direct consistency, but is not an independent PyTorch comparison. No classification accuracy claim is made. |
| L3 — training state | Not applicable to this inference-only deployment check. |
| L4 — public workflow | Passed for this configuration: `swift deploy`, `GET /health`, `GET /v1/models`, and eight `POST /v1/chat/completions` requests returned sequence-classification outputs. |

The task-scoped pytest run completed with one passed test, zero failures and zero skips; the process exit code was zero. The test used Swift 4.6.0.dev0. The local checkpoint, task-scoped runner and raw logs are retained outside this public repository. A portable public test entry point and independent PyTorch L2 comparison remain to be published and verified.

An earlier logprobs-oriented attempt failed. Its root cause was not established by this HTTP classification check, and that failure remains separate. This result does not cover external ingress, vLLM, model quality, training, or a general sequence-classification deployment claim.
