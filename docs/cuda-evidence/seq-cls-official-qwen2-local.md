# Sequence classification service: fixed linked examples

The [fixed upstream directory](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls) contains the linked `server.sh` and `client.py` entrypoints. Both ran on one NVIDIA CUDA GPU with the same local Qwen2 sequence classification checkpoint, FP32, two labels, vLLM V1, and their original public message. The task-local copies resolved the checkpoint placeholder only. The tested Swift source is [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); the [delivered Jittor adapter revision](https://github.com/King-Wood-Shen/jittor/commit/aebf8f4289660122f47d341da6250385b7b5a12f) selects Triton attention and `NO_COMPILATION` for the implicit FP32 V1 defaults. Explicit backend choices retain their own behavior.

## Actual result and reference

Both original service entrypoints exited zero and returned label `1`. The CUDA process enforced a fallback error policy from launch; its cumulative fallback count stayed at zero. The two linked entrypoints are therefore 2 passed, 0 failed, 0 skipped for this checkpoint and input.

An independent native PyTorch CUDA reference used the same checkpoint, actual token IDs and vLLM `LAST` pooling position for both entrypoints. The maximum absolute logit difference was `0.0218987` against the frozen `0.05` limit, relative L2 was `0.00425415` against `0.02`, and both predicted labels matched. The maximum softmax probability difference was `0.000141484`. This is a matched-position numerical comparison; an earlier comparison using the native model's default non-PAD position failed and remains a separate result.

This establishes actual CUDA execution and the fixed service workflow (L1 and legacy workflow L4), plus bounded independent numerical quality (L2). Training state and resume (L3) do not apply to these inference-only entrypoints. Public synchronized performance was not measured.

## Reproduction boundary and limits

The public entrypoints are `swift deploy --model "$CHECKPOINT_DIR" --infer_backend vllm --task_type seq_cls --num_labels 2` and `python examples/deploy/seq_cls/client.py`, with the script's checkpoint placeholder resolved to the same local model directory. The second entrypoint invokes `run_deploy` before sending its fixed message. These are public reproduction entrypoints, not a literal copy of the machine-specific orchestration command; the original task-local runner and raw logs remain outside this repository.

The earlier unadapted default FlexAttention/FX failure remains recorded. This result covers one local checkpoint, FP32, the original fixed message and the delivered task-local adapter revision. It does not certify other checkpoints, explicit backend choices, alternative pooling semantics or the repository default integrated runtime. The [earlier selected HTTP batch](seq-cls-http-qwen2-local.md) has a different Swift source and lacks an independent native L2 reference; it is retained separately and is not used to complete the current fixed-link claim.
