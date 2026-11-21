# Original Qwen3 text reranker: bounded CUDA result

[Official Swift example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reranker.py) · [Validation record](../validation.en.md#examples-infer-demo-reranker-py)

The pinned `run_qwen3_reranker` text function was exercised with the original public **Qwen3-Reranker-4B** weights, FP16 and one fixed query/document pair (85 encoded tokens). A verified complete local copy replaced the remote model identifier. The local path needed an explicit `qwen3_reranker` model type to avoid registry ambiguity; the other public function arguments were retained. The `flash_attention_2` interface used a task-local math backend adapter, so this result does not validate a native FlashAttention kernel.

| Level | Bounded result |
|---|---|
| L1 | Passed on one NVIDIA CUDA GPU. Model parameters and the score were on CUDA; fallback count was zero. |
| L2 | Independent native PyTorch CPU score `0.9982008934`; adapted CUDA score `0.9982177615`. Absolute difference `0.0000168681` was below the frozen `0.005` limit on the same encoded input. |
| L3 | Not applicable: inference has no training or checkpoint state. |
| L4 | The pinned public text function returned `scores: [0.998217761516571]` and exited zero. This is a single-input function result, not a full inference-suite result. |

The CUDA candidate and the independent CPU reference both exited zero. The candidate used Swift `ff512877` / 4.5.2 and task-local Jittor/compat `507742d`; the native reference used PyTorch 2.11. Earlier startup attempts failed and remain in the private original record. The official visual-model branch has a [separate bounded record](reranker-infer-qwen3-vl-local.md); other inputs, native fused FlashAttention execution and broader core checks remain unverified. Together with the separate visual result, this completes the fixed linked example for two tested CUDA configurations. Original machine-specific commands, logs, paths, job identifiers and evidence hashes remain outside this public repository.
