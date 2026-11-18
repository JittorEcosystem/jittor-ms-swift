# Validation records

[中文](validation.md) · [English](validation.en.md)

Unit tests first; then common workflows, extensions, scaling and specialized tasks.

[Support matrix](support.en.md) · [Testing](testing.en.md)

<a id="unit-tests"></a>

## Unit tests

Only unchanged official upstream test cases are counted here. Parameterized cases count by collected node; L1–L4 overlap and must not be summed. L4 counts companion performance comparisons. Historical results do not certify current default pins.

[Upstream test source index](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests) (source index, not execution evidence).

| Category | CPU/host cases | CUDA L1 | CUDA L2 | CUDA L3 | CUDA L4 |
|---|---:|---:|---:|---:|---:|
| Message preprocessing | 7 | 0 | 0 | 0 | 0 |
| Inference and request limits | 3 | 3 | 0 | 0 | 0 |
| Teacher outputs and scheduling | 8 | 5 | 5 | 0 | 3 |
| Alignment loss | 0 | 4 | 4 | 0 | 0 |
| Training, loss and sampling | 0 | 34 | 31 | 0 | 7 |
| Utility computation | 7 | 5 | 5 | 0 | 5 |
| Total | 25 | 51 | 45 | 0 | 15 |

CUDA L1 and L2 are bounded selected cases; L3 has no accepted cases. The raw execution evidence is retained outside this public summary; publication is pending.

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 25 original host cases; CUDA levels not applicable | Partially verified | Pending publication | Other host cases |
| NVIDIA / CUDA | L1 51, L2 45, L3 0, L4 15 | Partially verified | Pending publication | Other official nodes and current default pins |
| AMD / ROCm | — | Unverified | — | — |
| Ascend | — | Unverified | — | — |

<a id="examples-train-tuners-lora"></a>

## LoRA efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | synthetic tiny Llama FP32, Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 2 configs | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-full"></a>

## Full-parameter fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | synthetic tiny Llama FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full) | Historical reuse needs recheck against this repository. |

<a id="examples-train-qlora"></a>

## Quantized LoRA fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B NF4; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-qlora) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo"></a>

## GRPO reinforcement learning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-grpo) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-grpo) | Historical reuse needs recheck against this repository. |

<a id="examples-train-rlhf-dpo"></a>

## DPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/dpo)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; Prior source revision in fixed published record | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-dpo) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-dpo) | Historical reuse needs recheck against this repository. |

<a id="examples-train-rlhf-rm"></a>

## Reward-model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/rm)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-rm) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-rm) | Historical reuse needs recheck against this repository. |

<a id="examples-train-rlhf-ppo"></a>

## PPO reinforcement learning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-ppo) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-ppo) | Historical reuse needs recheck against this repository. |

<a id="examples-train-rlhf-gkd"></a>

## GKD knowledge distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-gkd) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-gkd) | Historical reuse needs recheck against this repository. |

<a id="examples-infer"></a>

## Language-model inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | TinyLlama; Prior source revision in fixed published record | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer) | Historical reuse needs recheck against this repository. |

<a id="examples-infer-vllm"></a>

## vLLM inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-deploy"></a>

## Model serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; Prior source revision in fixed published record | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-export-merge-lora-sh"></a>

## LoRA weight merging

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/merge_lora.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-export-merge-lora-sh) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-export-merge-lora-sh) | Historical reuse needs recheck against this repository. |

<a id="examples-eval-llm"></a>

## Language-model evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-pretrain"></a>

## Continued pretraining

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/pretrain)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; Prior source revision in fixed published record | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-pretrain) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-pretrain) | Historical reuse needs recheck against this repository. |

<a id="examples-train-multimodal"></a>

## Joint multimodal fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-base-to-chat"></a>

## Base-to-chat fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/base_to_chat)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-base-to-chat) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-infer-transformers"></a>

## Transformers inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-1.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-transformers) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-transformers) | Historical reuse needs recheck against this repository. |

<a id="examples-infer-sglang"></a>

## SGLang inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-infer-lmdeploy"></a>

## LMDeploy inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-deploy-lora"></a>

## LoRA serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | synthetic tiny Llama FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Regression failed | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-lora) | Latest adapted regression failed; prior result and failure remain in the fixed record. No pass promoted. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-app"></a>

## Interactive applications

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/app)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-export-quantize"></a>

## Quantized model export

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-rlhf-opsd"></a>

## OPSD on-policy distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/opsd)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; Prior source revision in fixed published record | Tested config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-opsd) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-rlhf-cpo-sh"></a>

## CPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/cpo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-cpo-sh) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-cpo-sh) | Historical reuse needs recheck against this repository. |

<a id="examples-train-rlhf-kto-sh"></a>

## KTO preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/kto.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-kto-sh) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-kto-sh) | Historical reuse needs recheck against this repository. |

<a id="examples-train-rlhf-mpo-sh"></a>

## MPO mixed preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/mpo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-mpo-sh) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-rlhf-orpo-sh"></a>

## ORPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/orpo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-orpo-sh) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-orpo-sh) | Historical reuse needs recheck against this repository. |

<a id="examples-train-rlhf-simpo-sh"></a>

## SIMPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/simpo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B, Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 2 configs | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-simpo-sh) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-simpo-sh) | Historical reuse needs recheck against this repository. |

<a id="examples-eval-train-eval"></a>

## Training with evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/train_eval)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-eval-train-eval) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-eval-eval-url"></a>

## Online endpoint evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/eval_url)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-eval-vlm"></a>

## Vision-language evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/vlm)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-multimodal-rlhf-dpo"></a>

## Multimodal DPO training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/dpo)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-multimodal-rlhf-gkd"></a>

## Multimodal GKD distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/gkd)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-embedding"></a>

## Embedding-model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/embedding)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; Prior source revision in fixed published record | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-embedding) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-reranker"></a>

## Reranker training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; Prior source revision in fixed published record | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-reranker) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-seq-cls"></a>

## Classification and regression training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; Prior source revision in fixed published record | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-seq-cls) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-agent"></a>

## Agent fine-tuning and loss weighting

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-think-model"></a>

## Reasoning-model fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-cached-dataset"></a>

## Cached-dataset training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-cached-dataset) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-early-stop"></a>

## Early-stopping training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/early_stop)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-1.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-early-stop) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-new-special-tokens"></a>

## Fine-tuning with new special tokens

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/new_special_tokens)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-new-special-tokens) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-packing"></a>

## Sequence-packed training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/packing)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-packing) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-packing) | Historical reuse needs recheck against this repository. |

<a id="examples-train-padding-free"></a>

## Padding-free training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/padding_free)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; Prior source revision in fixed published record | Historical pass | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-padding-free) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-padding-free) | Historical reuse needs recheck against this repository. |

<a id="examples-train-predict-with-generate"></a>

## Generation-based training evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/predict_with_generate)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-predict-with-generate) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-rft"></a>

## Rejection-sampling fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rft)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-streaming"></a>

## Streaming-data training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/streaming)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-streaming) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-deploy-agent"></a>

## Agent serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/agent)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-deploy-bert"></a>

## BERT serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-deploy-embedding"></a>

## Embedding serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-deploy-reranker"></a>

## Reranker serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-deploy-reward-model"></a>

## Reward-model serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reward_model)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | InternLM2 reward; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-reward-model) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-deploy-seq-cls"></a>

## Sequence-classification serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-flash-attention-3"></a>

## FlashAttention 3 training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/flash_attention_3)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-liger"></a>

## Liger-accelerated training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/liger)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-liger) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-moe"></a>

## MoE model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/moe)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; Prior source revision in fixed published record | Historical pass | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-moe) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-plugins"></a>

## Training plugin extensions

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-sampler-distill"></a>

## Distillation data sampling

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/distill)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-sampler-sample"></a>

## Model-generated data sampling

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/sample)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-custom"></a>

## Custom models, datasets and templates

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-ascend-activation-cpu-offload"></a>

## Activation CPU-offloaded training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/activation_cpu_offload)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-export-ollama-sh"></a>

## Ollama model export

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/ollama.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-export-push-to-hub-sh"></a>

## Publishing models to the Hub

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/push_to_hub.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-infer-demo-agent-py"></a>

## Agent inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_agent.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-infer-demo-bert-py"></a>

## BERT classification inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-infer-demo-embedding-py"></a>

## Embedding inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_embedding.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-infer-demo-grounding-py"></a>

## Visual grounding inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_grounding.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-infer-demo-mllm-py"></a>

## Multimodal inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_mllm.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-infer-demo-reranker-py"></a>

## Reranker inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reranker.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-infer-demo-reward-model-py"></a>

## Reward-model inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reward_model.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | InternLM2 reward; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-demo-reward-model-py) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-infer-demo-vllm-reasoning-parser-py"></a>

## Reasoning output parsing

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_vllm_reasoning_parser.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-multimodal-audio-sh"></a>

## Audio-model fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/audio.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-multimodal-caption-sh"></a>

## Image-captioning fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/caption.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-multimodal-grounding-sh"></a>

## Visual-grounding fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/grounding.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-multimodal-ocr-sh"></a>

## OCR fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/ocr.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-multimodal-video-sh"></a>

## Video-understanding fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/video.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-full-dft-sh"></a>

## Dynamic fine-tuning (DFT)

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/dft.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full-dft-sh) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-multimodal-rlhf-kto-sh"></a>

## Multimodal KTO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/kto.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-optimizer-muon-sh"></a>

## Muon optimizer training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muon.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muon-sh) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-optimizer-muonclip-sh"></a>

## MuonClip optimizer training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muonclip.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muonclip-sh) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muonclip-sh) | Historical reuse needs recheck against this repository. |

<a id="examples-train-tuners-adalora"></a>

## AdaLoRA efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adalora)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-1.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-adalora) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-adapter"></a>

## adapter efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adapter)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; Prior source revision in fixed published record | Historical pass | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-adapter) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-boft"></a>

## boft efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/boft)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; Prior source revision in fixed published record | Tested config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-boft) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-bone"></a>

## bone efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/bone)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-bone) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-dora"></a>

## DoRA efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/dora)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | synthetic tiny Llama FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-dora) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-galore"></a>

## GaLore efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/galore)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B FP32; Prior source revision in fixed published record | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-galore) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-galore) | Historical reuse needs recheck against this repository. |

<a id="examples-train-tuners-lisa"></a>

## lisa efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lisa)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lisa) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-llamapro"></a>

## llamapro efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/llamapro)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-llamapro) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-longlora"></a>

## longlora efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/longlora)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-lora-ga"></a>

## lora-ga efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora-ga)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora-ga) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-neftune"></a>

## neftune efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/neftune)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; Prior source revision in fixed published record | Tested config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-neftune) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-olora"></a>

## olora efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/olora)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-olora) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-pissa"></a>

## pissa efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/pissa)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Tested config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-pissa) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-reft"></a>

## reft efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-unsloth"></a>

## unsloth efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/unsloth)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo-internal-gspo-sh"></a>

## GSPO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/gspo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo-internal-rloo-sh"></a>

## RLOO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/rloo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo-internal-reinforce-plus-plus-sh"></a>

## REINFORCE++ training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/reinforce_plus_plus.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo-internal-sapo-sh"></a>

## SAPO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/sapo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo-internal-fipo-sh"></a>

## FIPO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/fipo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo-internal-chord-sh"></a>

## CHORD training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/chord.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo-internal-real-sh"></a>

## REAL training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/real.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-all-to-all"></a>

## All-to-all parallel training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/all_to_all)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-multi-gpu"></a>

## Multi-GPU distributed training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-gpu)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multi-gpu) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Historical Ascend reuse record | Recheck pending | [Fixed prior public record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multi-gpu) | Historical reuse needs recheck against this repository. |

<a id="examples-train-multi-node"></a>

## Multi-node distributed training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-sequence-parallel"></a>

## Sequence-parallel training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron"></a>

## Megatron supervised fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-dense"></a>

## Megatron dense-model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/dense)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-embedding"></a>

## Megatron embedding training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/embedding)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-export"></a>

## Megatron checkpoint conversion

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/export)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-fp8"></a>

## Megatron FP8 training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-grpo"></a>

## Megatron GRPO training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-lora"></a>

## Megatron LoRA fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-mcore-bridge"></a>

## Megatron Bridge full and LoRA fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/mcore_bridge)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-moe"></a>

## Megatron MoE training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-multimodal"></a>

## Megatron multimodal training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-reranker"></a>

## Megatron reranker training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/reranker)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-seq-cls"></a>

## Megatron sequence-classification training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/seq_cls)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-rlhf-dpo"></a>

## Megatron DPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/dpo)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-rlhf-gkd"></a>

## Megatron GKD knowledge distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/gkd)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-rlhf-kto"></a>

## Megatron KTO preference optimization

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/kto)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-rlhf-rm"></a>

## Megatron Reward-model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/rm)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-ray-gkd"></a>

## Ray-orchestrated Megatron GKD distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/gkd)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-ray-grpo"></a>

## Ray-orchestrated Megatron GRPO training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-pretrain-sh"></a>

## Megatron pretraining

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/pretrain.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-base-to-chat-sh"></a>

## Megatron base-to-chat fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/base_to_chat.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-long-text-sh"></a>

## Megatron long-context training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/long_text.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-muon-sh"></a>

## Megatron Muon optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/muon.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-grpo-sapo-sh"></a>

## Megatron SAPO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/sapo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-grpo-real-sh"></a>

## Megatron REAL training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/real.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-notebook-qwen2-5-self-cognition"></a>

## Self-cognition fine-tuning notebooks

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-notebook-qwen2-5-vl-grounding"></a>

## Visual grounding notebook

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-vl-grounding)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-notebook-qwen2vl-ocr"></a>

## OCR notebooks

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-benchmark"></a>

## Megatron training benchmarks

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/benchmark)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-deepseek-ocr"></a>

## DeepSeek-OCR model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-deepseek-vl2"></a>

## DeepSeek-VL2 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_vl2)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-gemma4"></a>

## Gemma 4 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-glm-4-6v"></a>

## GLM-4.6V model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/glm-4.6v)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-gpt-oss"></a>

## GPT-OSS model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gpt_oss)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-hunyuan-ocr"></a>

## Hunyuan-OCR model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/hunyuan_ocr)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-internvl3"></a>

## InternVL3 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/internvl3)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-keye"></a>

## Keye model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/keye)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-llama4"></a>

## Llama 4 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/llama4)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-minicpmv"></a>

## MiniCPM-V model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/minicpmv)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-nemotron"></a>

## Nemotron model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/nemotron)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-ovis2"></a>

## Ovis2 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/ovis2)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-paddle-ocr"></a>

## PaddleOCR model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/paddle_ocr)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-qwen3-5"></a>

## Qwen3.5 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-qwen3-next"></a>

## Qwen3-Next model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_next)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-qwen3-omni"></a>

## Qwen3-Omni model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_omni)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-qwen3-tts"></a>

## Qwen3-TTS model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-qwen3-vl"></a>

## Qwen3-VL model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-megatron-export-py"></a>

## Megatron Export

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/export.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-megatron-pt-py"></a>

## Megatron Pretraining

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/pt.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-megatron-rlhf-py"></a>

## Megatron Preference and reinforcement learning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/rlhf.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-megatron-sft-py"></a>

## Megatron Supervised fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/sft.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-app-py"></a>

## Application interaction

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/app.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-deploy-py"></a>

## Deployment

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/deploy.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-eval-py"></a>

## Evaluation

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/eval.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-export-py"></a>

## Export

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/export.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-infer-py"></a>

## Inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/infer.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-merge-lora-py"></a>

## LoRA merging

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/merge_lora.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-pt-py"></a>

## Pretraining

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/pt.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-rlhf-py"></a>

## Preference and reinforcement learning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rlhf.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-rollout-py"></a>

## Rollout service

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rollout.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-sample-py"></a>

## Sample generation

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sample.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-sft-py"></a>

## Supervised fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sft.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="swift-cli-web-ui-py"></a>

## Web interface

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/web_ui.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

