# Official unit-test evidence review, December 6, 2026

[中文](unit-review-20261206.md) · [Unit-test validation](../../docs/validation.en.md#unit-tests)

Results are deduplicated by complete pytest ID at pinned upstream [MS-Swift 4.5.2 · ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2). This review adds four bounded Jittor CUDA L1 original-test passes to the public count. Full acceptance depends on the applicable numerical, state, and performance requirements. Raw logs, cluster identifiers, and model files are retained privately.

<a id="nemotron"></a>

## A · Nemotron and Guard numerical diagnostics

- The unchanged `tests/llm/test_custom.py::TestCustom::test_custom_model` passed on independent PyTorch and Jittor for Nemotron Mini 4B FP16. All 324 Jittor parameter tensors and the buffer were on CUDA, the fallback counter stayed at zero, and both original-test replies matched.
- Matched same-GPU L4 runs gave Jittor/PyTorch synchronized latency ratios of 1.66 and 1.69 across the two template paths and a peak-memory ratio of approximately 1.00. The frozen bounds were 3× latency and 2× peak memory. The independent logits comparison remains unaccepted.
- Qwen3Guard and YuFeng runs supplied diagnostic evidence. The YuFeng comparison found a difference at the attention output. L2 remains open.

## B · Multimodal processors

The five fixed original tests passed in both Jittor and independent PyTorch. The two image cases had equal saved raw values. Jittor captured image `pixel_values` on CUDA, while the PyTorch reference outputs were on CPU. Matched-device CUDA comparison is still unverified.

| Original test | Captured Jittor output placement | Cross-backend raw output |
|---|---|---|
| `test_qwen2_5_omni_image` | CUDA `pixel_values`, other outputs on CPU | Equal |
| `test_qwen2_5_vl_image` | CUDA `pixel_values`, other outputs on CPU | Equal |
| `test_qwen2_5_omni_audio` | CPU | Different |
| `test_qwen2_5_omni_video` | CPU | Different |
| `test_qwen2_5_omni_video_use_audio_in_video` | CPU | Different |

Placement describes the captured test outputs before comparison. These results do not add selected CUDA L1 nodes.

## C · CPU original tests

The four top-k assembly originals passed on CPU with exact numerical parity. L4 is inapplicable as recorded in [validation](../../docs/validation.en.md#unit-tests). The three CPU adapter cases reuse their passed original assertions. Independent cross-backend weight or logits captures are still incomplete. This review adds no selected host or CUDA nodes for C.

## D · SGLang and quantized export

- [SGLang engine and infer](../../docs/validation-d-sglang-engine-infer-original-20261206.md) passed the independent native PyTorch/SGLang originals. Corresponding Jittor CUDA passes remain unverified. The stream original produced a passing JUnit report without an observed nonempty streamed reply.
- The reviewed Jittor CUDA original passes for [BERT GPTQ](../../docs/validation-d-export-bert-gptq-original-20261205.md), [FP8](../../docs/validation-d-export-fp8-native-20261205.md), and [Reward GPTQ](../../docs/validation-d-export-reward-gptq-native-20261205.md) are included in L1. Reward L2 remains failed because the bootstrap lower bound of −0.024 fell below the frozen −0.02 threshold. See those records for the remaining scope.
