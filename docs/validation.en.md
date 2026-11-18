# Validation records

[中文](validation.md) · [English](validation.en.md)

Unit tests first; then common workflows, extensions, scaling and specialized tasks.

Representative configurations and results by task and device.

[Support matrix](support.en.md) · [Testing](testing.en.md)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-lora"></a>

## LoRA efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Synthetic tiny Llama FP32 rank-4 q_proj/v_proj LoRA via public Swift Trainer: fresh-process checkpoint resume, 183 cross-runtime arrays; maximum absolute error 9.54e-7. A separate CUDA-16 Qwen2-0.5B FP32 LoRA + NEFTune alpha-5 three-step same-noise comparison also passed (5,727 comparisons, zero failures; 336 trainable tensors updated), without promoting task-wide support. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. The CUDA-16 entry covers only single-GPU Qwen2-0.5B FP32 LoRA rank 8 with NEFTune alpha 5 for three steps; resume, other models/precisions/multi-GPU, and package-wide support remain unverified. Its runner used the new-repository source checkout plus the retained observer hash; runtime core/compat came from the independent task overlay VCS commit. The integration package version check ran from the source path; wheel installation was not validated. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-full"></a>

## Full-parameter fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Synthetic tiny Llama FP32 FULL SFT: three seeds, three updates per seed; complete gradient/parameter trajectory comparison, maximum absolute error 4.77e-7. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | full-fp16 (tiny Llama / full tuner / FP16); source: 6d7b338e5860b8e1247d1fe63b8a61f9a292b765 + f7d97aa7e5851f315132011cf92d58b8a2515160 | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Acceptance requires the recorded base plus overlay, not the base alone. Full restore and the current source still need checking. |

<a id="examples-train-qlora"></a>

## Quantized LoRA fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Quantized LoRA fine-tuning; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Functional/historical evidence retained; new-repository tests pending audit | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-grpo"></a>

## GRPO reinforcement learning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | GRPO reinforcement learning; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Functional/historical evidence retained; new-repository tests pending audit | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | grpo-12 (tiny Llama); source: 70eb1f036217de3d6703c17636d74a4519a4c802 | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Fresh-process PPO restore, larger models and new configurations require independent validation. |

<a id="examples-train-rlhf-dpo"></a>

## DPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/dpo)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | DPO preference optimization; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record.; Reconciled 2026-11-09: Pure sigmoid DPO public Swift RLHF one-step CUDA (161087.409). Only the configurations named in the receipts. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record.; No whole-directory support promotion. Model, precision, backend, length and retained-failure limitations are recorded per receipt. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | dpo-3 (tiny Llama / world1); source: 运行基线 0b872e5dd；训练源归属见 coverage/source 7f396c615 | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Full DPO restore, longer runs, full-size models and other optimizers are not covered. |

<a id="examples-train-rlhf-rm"></a>

## Reward-model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/rm)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Reward-model training; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | rm-restore (tiny Llama / full tuner); source: b80f5e0f30c39bfae97b2b576f1fbe5945111743 | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Other models, source revisions, world sizes and strict trajectory equivalence do not inherit acceptance. |

<a id="examples-train-rlhf-ppo"></a>

## PPO reinforcement learning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | PPO reinforcement learning; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Functional/historical evidence retained; new-repository tests pending audit | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | ppo-train (tiny Llama); source: b80f5e0f30c39bfae97b2b576f1fbe5945111743 | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Fresh-process PPO restore, larger models and new configurations require independent validation. |

<a id="examples-train-rlhf-gkd"></a>

## GKD knowledge distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | GKD knowledge distillation; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Functional/historical evidence retained; new-repository tests pending audit | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| NVIDIA / CUDA | 2026-11-18: Qwen2-0.5B, FP32, LoRA, offline four-row fixture; one step each for full vocab and top-k16; independent CUDA checkpoint reload | Validation passed | [188171.121 raw evidence and hashes](cuda-evidence/public-swift-gkd-188171-121.md) · [exact test sources](../tools/cuda_validation/gkd/README.md) | These two one-step configurations only; complete upstream suite, larger models and multi-GPU training remain untested; 188171.117 failure retained. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | gkd-12 (tiny Llama); source: 70eb1f036217de3d6703c17636d74a4519a4c802 | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Fresh-process PPO restore, larger models and new configurations require independent validation. |

<a id="examples-infer"></a>

## Language-model inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Language-model inference; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record.; Reconciled 2026-11-09: SWIFT-INFER-CLI-QWEN25 (161535.257). Only the configurations named in the receipts. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record.; No whole-directory support promotion. Model, precision, backend, length and retained-failure limitations are recorded per receipt. |
| NVIDIA / CUDA | 2026-11-18: local two-row Qwen2.5-1.5B-Instruct dataset through public `swift infer --val_dataset --stream true`, TransformersEngine/Jittor CUDA; 188171.148 strict pytest 1 pass, fallback 0. | Bounded validation passed | [Original evidence and 16 hashes](cuda-evidence/public-swift-infer-dataset-188171-148.md) · [Portable exact test sources](../tools/cuda_validation/swift_infer_dataset_v6/README.md) | Only the adapted local two-row configuration; original remote Qwen2-7B/Alpaca, full upstream test, other engines and answer quality remain untested. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | inference-public (Qwen3 0.6B / tiny Llama); source: Qwen: 2fdaa978d2a955b2144e682d825b164670980e69 + 五文件 diff；sampling: b735e3ac21600c0a3cb9ae8dfe9bcb4900941c0d | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | New models, external engines, serving and quantized export do not inherit acceptance. |

<a id="examples-infer-vllm"></a>

## vLLM inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deploy"></a>

## Model serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Model serving; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record.; Reconciled 2026-11-09: AGENT-HTTP-DEPLOY (161535.236); AGENT-OPENAI-SDK-CLIENT (161535.241); AGENT-SWIFT-INFER-CLIENT (161535.244); AGENT-OPENAI-TEXT-COMPLETION (161535.249); Swift InferClient base stream/InferStats (161535.284); Public OpenAI SDK tool-result roundtrip on Swift Transformers CUDA (161535.290); Public Swift InferClient infer_async nonstream two-request CUDA (161535.292). Only the configurations named in the receipts. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record.; No whole-directory support promotion. Model, precision, backend, length and retained-failure limitations are recorded per receipt. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-export-merge-lora-sh"></a>

## LoRA weight merging

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/merge_lora.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | LoRA weight merging; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | merge-export (Qwen3 BF16 LoRA / 历史独立 tiny fixture); source: 0b872e5dd；38a8be407db33e3fee1890abe7310173b301d511 | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | New models, external engines, serving and quantized export do not inherit acceptance. |

<a id="examples-eval-llm"></a>

## Language-model evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-pretrain"></a>

## Continued pretraining

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/pretrain)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Continued pretraining; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Functional/historical evidence retained; new-repository tests pending audit | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| NVIDIA / CUDA | 2026-11-18: Qwen2-0.5B, local four rows, FP32 weights / FP16 autocast / LoRA; eight attempts, three real overflow skips, five updates and independent CUDA checkpoint reload | Bounded validation passed | [188171.134 raw evidence and hashes](cuda-evidence/public-swift-pretrain-188171-134.md) · [exact test sources](../tools/cuda_validation/pretrain/README.md) | Original upstream node not directly executed; other models, precisions, multi-GPU and complete official tests untested; earlier failures retained. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | pt-12 (tiny Llama); source: 70eb1f036217de3d6703c17636d74a4519a4c802 | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Fresh-process PPO restore, larger models and new configurations require independent validation. |

<a id="examples-train-multimodal"></a>

## Joint multimodal fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-base-to-chat"></a>

## Base-to-chat fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/base_to_chat)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B Base public LoRA SFT: three training rows, one update,336 changed tensors, observed label mask and saved checkpoint. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Two bounded public routes share one run, not two independent experiments. ROUGE/BLEU are zero, with no quality claim. Original SlurmFAILED came from a postprocessing path assumption; corrected verification reused artifacts without retraining. No OCR/VL, other models, resume, performance or global507742d-pin claim. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-infer-transformers"></a>

## Transformers inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-1.5B FP32/eager single-GPU inference, greedy generation and bounded incremental KV cache: 232 arrays compared and 338 parameter hashes checked. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | inference-public (Qwen3 0.6B / tiny Llama); source: Qwen: 2fdaa978d2a955b2144e682d825b164670980e69 + 五文件 diff；sampling: b735e3ac21600c0a3cb9ae8dfe9bcb4900941c0d | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | New models, external engines, serving and quantized export do not inherit acceptance. |

<a id="examples-infer-sglang"></a>

## SGLang inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-infer-lmdeploy"></a>

## LMDeploy inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deploy-lora"></a>

## LoRA serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Jittor-ms-swift LoRA HTTP serving: pinned Swift 4.5.2 source, Transformers deploy_main with the Jittor Torch shim, RTX 4090 and FP32 tiny Llama; all six fixed official HTTP InferClient requests succeeded and matched direct LoRA text, all model parameters were resident on Jittor CUDA with zero fallback delta, and LoRA changed next-token logits (maximum absolute delta 0.00247645). An additional official test_pt node passed on Slurm 157912 with a local tiny Llama/adapter injection and one non-streaming plus one streaming request; the intermittent 157866 empty-output failure was not reproduced. The latest strengthened per-token logprobs regression (Slurm 158963) passed non-streaming checks but failed the strict streaming assertion because the final content token had no logprobs.; Reconciled 2026-11-09: DEPLOY-MULTILORA-QWEN (161535.279). Only the configurations named in the receipts. | Latest adapted regression failed; prior bounded test evidence retained | [Configuration and evidence hashes](../support/accepted-configurations.json) | Covers only the supplied tiny Llama FP32 checkpoint, one GPU, Swift Transformers HTTP backend and six fixed requests. All greedy texts were identical due to early stopping; adapter activation is evidenced by measured next-token logit differences. vLLM was not installed. Other model sizes, dtypes, serving backends and compatibility pin 0a23c2410cf3571e15200466b4caf4019f90d8cf were not covered (the actual core/compat candidate was fa124604ffbca11ec2236b647d0725621d5b1298). The focused official node on Slurm 157912 passed but did not reproduce the intermittent 157866 empty-output failure; its root cause remains unresolved, so this does not establish a fix. The latest strengthened per-token streaming logprobs assertion failed on Slurm 158963: the final content token with finish_reason=length returned logprobs=None, although the request completed and fallback delta was 0. The root cause is unconfirmed and no fix is verified.; No whole-directory support promotion. Model, precision, backend, length and retained-failure limitations are recorded per receipt. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-app"></a>

## Interactive applications

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/app)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-export-quantize"></a>

## Quantized model export

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-rlhf-opsd"></a>

## OPSD on-policy distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/opsd)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Reconciled 2026-11-09: Public Swift GKD/OPSD three-seed training and checkpoint restore (161535.202). Only the configurations named in the receipts. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | No whole-directory support promotion. Model, precision, backend, length and retained-failure limitations are recorded per receipt. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-rlhf-cpo-sh"></a>

## CPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/cpo.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | CPO preference optimization; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Functional/historical evidence retained; new-repository tests pending audit | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | cpo-3 (tiny Llama / world1); source: 运行基线 0b872e5dd；训练源归属见 coverage/source 7f396c615 | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Full DPO restore, longer runs, full-size models and other optimizers are not covered. |

<a id="examples-train-rlhf-kto-sh"></a>

## KTO preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/kto.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | KTO preference optimization; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Functional/historical evidence retained; new-repository tests pending audit | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | kto-3 (tiny Llama / world1); source: 运行基线 0b872e5dd；训练源归属见 coverage/source 7f396c615 | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Full DPO restore, longer runs, full-size models and other optimizers are not covered. |

<a id="examples-train-rlhf-mpo-sh"></a>

## MPO mixed preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/mpo.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Bounded Qwen2-0.5B FP32 mixed-preference scalar convergence on one repeated local row, retained12000step native/candidate traces, plus one real public RLHF-step pytest; fallback0. Original strict tensor/gradient failures retained. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to one local row/seed scalar convergence and one public-path step; not original official inputs, generalization, reload, multi-GPU or current global507. Original strict failure and155402 receipt-parsing failure remain. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-rlhf-orpo-sh"></a>

## ORPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/orpo.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | ORPO preference optimization; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Functional/historical evidence retained; new-repository tests pending audit | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | orpo-3 (tiny Llama / world1); orpo-full (完整 Llama 1.1B / FP32 / world2); source: 运行基线 0b872e5dd；训练源归属见 coverage/source 7f396c615; 6ef73a4351f7cbe4ddc6b296b56f6a75da59e8c6 | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Full DPO restore, longer runs, full-size models and other optimizers are not covered.; Other models, source revisions, world sizes and strict trajectory equivalence do not inherit acceptance. |

<a id="examples-train-rlhf-simpo-sh"></a>

## SIMPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/simpo.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | SIMPO preference optimization; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Functional/historical evidence retained; new-repository tests pending audit | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | simpo-3 (tiny Llama / world1); source: 7f396c615 | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Full DPO restore, longer runs, full-size models and other optimizers are not covered. |

<a id="examples-eval-train-eval"></a>

## Training with evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/train_eval)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Pinned repository95a5953 and core/compat507742d: public SftArguments/sft_main completed five Qwen2-0.5B LoRA steps; EvalScope1.14.1 completed ten zero-shot GSM8K main/test generations. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the pinned five-step training and ten-row evaluation route. Accuracy20% is not a model-quality claim. Official test_train_eval_loop was not run; no claim covers that pytest, the full library, other models, precisions, datasets, performance or full numerical parity. Prior-pin failures remain recorded. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-eval-eval-url"></a>

## Online endpoint evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/eval_url)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-eval-vlm"></a>

## Vision-language evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/vlm)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-multimodal-rlhf-dpo"></a>

## Multimodal DPO training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/dpo)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-multimodal-rlhf-gkd"></a>

## Multimodal GKD distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/gkd)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-embedding"></a>

## Embedding-model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/embedding)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Historical Qwen embedding training assets (MRL/InfoNCE and mask/negative/eval); new-repository Qwen2-0.5B checkpoint-3 single-GPU public embedding inference on four local rows, reload and forward only. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | The new-repository check does not train or reproduce the official Qwen3-Embedding-0.6B/STSB workflow; it does not establish convergence, semantic/ranking quality, or other model configurations. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-reranker"></a>

## Reranker training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Reranker training; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Functional/historical evidence retained; new-repository tests pending audit | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-seq-cls"></a>

## Classification and regression training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Historical Qwen classification flow and two-rank training audit; new-repository check reloads the existing Qwen2-0.5B checkpoint-8 and verifies finite single-GPU logits without training. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Checkpoint reload does not verify parameter updates, convergence, or historical two-rank NCCL; limited to this configuration and sample, not the full official test. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-agent"></a>

## Agent fine-tuning and loss weighting

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-think-model"></a>

## Reasoning-model fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-cached-dataset"></a>

## Cached-dataset training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Public swift export --to_cached_dataset true exported four rows; swift sft --cached_dataset consumed the cache for two single-GPU FP32 LoRA steps on Qwen2-0.5B. The cache branch was observed, all rows had four supervised tokens, loss decreased finitely, gradients were finite, and 192 LoRA tensors changed. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the stated Qwen2-0.5B, four cached rows, one GPU, FP32 and two steps. It does not cover other models or data scales, FP16/BF16, fused optimizers, checkpoint save/restore, evaluation, distributed training, or the current global 77236a pin. Overall CUDA status remains governed by the official nodes, per-node placement traces and independent Torch comparison in scope.json. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-early-stop"></a>

## Early-stopping training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/early_stop)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-1.5B-Instruct with BF16 model and FP32 LoRA on one CUDA GPU: public Swift early-stop callback stopped at step3/12 after stable evaluation metrics, with three real evaluations. Grad-norm logging compatibility regression passed; LoRA-B became nonzero from the source-defined zero initialization. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the recorded public early-stop configuration. The original Slurm FAILED result is retained: training and callback completed, and corrected recursive artifact discovery passed offline without retraining. Zero initialization follows effective configuration and pinned source, without a separate pre-step snapshot; 193 of196 B tensors are nonzero, not every tensor updated. Eight legacy jittor_torch RECORD entries mismatch after overlapping compat installation; no whole-environment RECORD pass is claimed. This does not cover the current global77236a recipe, the full library, numerical parity, resume, multi-GPU or performance. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-new-special-tokens"></a>

## Fine-tuning with new special tokens

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/new_special_tokens)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B, one CUDA GPU, FP32 public Swift SFT for two steps; new token ID 151745, all 896 embedding-row scalars updated, fresh-process checkpoint-2 CUDA reload and eight-token generation passed with zero fallback. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the recorded Qwen2-0.5B FP32 two-step configuration and three fixed samples. The original default-fp16 NaN-gradient/non-update failure is retained; the explicit fp16=False configuration passed. This record does not grant support for other models, dtypes, multiple GPUs, the current global 77236a pin, or the complete official test suite. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-packing"></a>

## Sequence-packed training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/packing)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Sequence-packed training; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | packing (tiny Llama / BF16); source: 收据 7cfcc743d4637a9a7acedbb94d08e13430571e1a；源码归属 32a9372074e1173d818279bdcbccc05d4dabc28a | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Activation recomputation is not checkpoint resume. FlashAttention 3 and long contexts are not covered. |

<a id="examples-train-padding-free"></a>

## Padding-free training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/padding_free)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Padding-free training; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | packing (tiny Llama / BF16); source: 收据 7cfcc743d4637a9a7acedbb94d08e13430571e1a；源码归属 32a9372074e1173d818279bdcbccc05d4dabc28a | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Activation recomputation is not checkpoint resume. FlashAttention 3 and long contexts are not covered. |

<a id="examples-train-predict-with-generate"></a>

## Generation-based training evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/predict_with_generate)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | The same SFT generated eight tokens for one held-out row with public NLG metrics and sample mapping; raw generation IDs remain separate from serialized metric tokens. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Two bounded public routes share one run, not two independent experiments. ROUGE/BLEU are zero, with no quality claim. Original SlurmFAILED came from a postprocessing path assumption; corrected verification reused artifacts without retraining. No OCR/VL, other models, resume, performance or global507742d-pin claim. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-rft"></a>

## Rejection-sampling fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rft)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-streaming"></a>

## Streaming-data training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/streaming)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | New public Swift streaming SFT CUDA regression on one local Qwen2-0.5B FP32 batch; consumed inputs/labels, finite loss,168 parameter updates and zero fallback verified. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | One local FP32 Qwen2-0.5B batch, single GPU and serial dataloader only. No multi-process workers,epoch transitions,multi-GPU,resume,quality/performance or streaming HTTP claim; shared one-element epoch storage is not general 0D compatibility. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deploy-agent"></a>

## Agent serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/agent)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deploy-bert"></a>

## BERT serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deploy-embedding"></a>

## Embedding serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deploy-reranker"></a>

## Reranker serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deploy-reward-model"></a>

## Reward-model serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reward_model)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Bounded one-request Swift HTTP serving of the pinned FP16 InternLM2 reward model, compared against the direct Jittor score. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the same model revision, FP16, one fixed non-streaming request, one server process and one RTX 4090. Concurrent requests, streaming, throughput/latency benchmarks, model switching, multi-GPU and the full serving feature set were not tested. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deploy-seq-cls"></a>

## Sequence-classification serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-flash-attention-3"></a>

## FlashAttention 3 training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/flash_attention_3)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-liger"></a>

## Liger-accelerated training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/liger)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Liger-accelerated training; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Functional/historical evidence retained; new-repository tests pending audit | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-moe"></a>

## MoE model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/moe)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | MoE model training; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record. | Functional/historical evidence retained; new-repository tests pending audit | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-plugins"></a>

## Training plugin extensions

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-sampler-distill"></a>

## Distillation data sampling

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/distill)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-sampler-sample"></a>

## Model-generated data sampling

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/sample)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-custom"></a>

## Custom models, datasets and templates

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-ascend-activation-cpu-offload"></a>

## Activation CPU-offloaded training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/activation_cpu_offload)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-export-ollama-sh"></a>

## Ollama model export

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/ollama.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | The historical export log records Save Modelfile done; inventory metadata lists a 411-byte output/Modelfile. | Reuse export flow; loading pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | File contents and loading still need checking; there is no Ollama serving or NPU end-to-end acceptance. |

<a id="examples-export-push-to-hub-sh"></a>

## Publishing models to the Hub

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/push_to_hub.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-infer-demo-agent-py"></a>

## Agent inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_agent.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-infer-demo-bert-py"></a>

## BERT classification inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-infer-demo-embedding-py"></a>

## Embedding inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_embedding.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-infer-demo-grounding-py"></a>

## Visual grounding inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_grounding.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-infer-demo-mllm-py"></a>

## Multimodal inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_mllm.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-infer-demo-reranker-py"></a>

## Reranker inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reranker.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-infer-demo-reward-model-py"></a>

## Reward-model inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reward_model.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Bounded FP16 single-GPU InternLM2 reward scoring for one fixed conversation, compared against an independent native CUDA PyTorch reference. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to this model revision, FP16, one fixed input and one RTX 4090. Other inputs/precisions, batching or concurrent inference, multi-GPU, training and the complete official example directory remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-infer-demo-vllm-reasoning-parser-py"></a>

## Reasoning output parsing

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_vllm_reasoning_parser.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-multimodal-audio-sh"></a>

## Audio-model fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/audio.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-multimodal-caption-sh"></a>

## Image-captioning fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/caption.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-multimodal-grounding-sh"></a>

## Visual-grounding fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/grounding.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-multimodal-ocr-sh"></a>

## OCR fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/ocr.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-multimodal-video-sh"></a>

## Video-understanding fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/video.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-full-dft-sh"></a>

## Dynamic fine-tuning (DFT)

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/dft.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B BF16 public full SFT with DFT on one CUDA GPU: four finite-loss steps and258459 changed q_proj elements; native/CUDA fixed-logit error2.98e-8. DFT dispatch is supported by effective configuration and pinned installed source, without dynamic hook events. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to this four-row BF16 configuration. Original training-jobFAILED is retained; independent artifact validation153923 passed without retraining. Dynamic DFT trace count is zero: no dynamic branch-observation or full cross-backend loss/gradient/parameter-parity claim. Updates were checked for one q_proj tensor, not every parameter. No full-suite, quality, performance, other-model/precision, multi-GPU, resume or global507742d claim. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-multimodal-rlhf-kto-sh"></a>

## Multimodal KTO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/kto.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-optimizer-muon-sh"></a>

## Muon optimizer training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muon.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32 public muon full SFT completes three steps with zero fallback and290 changed tensors; independent native CPU/candidate CUDA fixed-gradient update comparison passes at atol0.002. QK clipping hits: 0. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Fixed-gradient oracle is native CPU against candidate CUDA, not full-training trajectory parity. Three steps establish neither quality nor convergence. Original training-job FAILED states remain; later audits check the same checkpoints without retraining. Muon uses the approved process-local non-optimizer logger shim and local_repo_path test adapter. MuonClip uses the pinned callback qk_clip_tau rather than the stale shell argument. No other-model, multi-GPU, performance or task-wide claim. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-optimizer-muonclip-sh"></a>

## MuonClip optimizer training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muonclip.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32 public muonclip full SFT completes three steps with zero fallback and290 changed tensors; independent native CPU/candidate CUDA fixed-gradient update comparison passes at atol0.002. QK clipping hits: 144. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Fixed-gradient oracle is native CPU against candidate CUDA, not full-training trajectory parity. Three steps establish neither quality nor convergence. Original training-job FAILED states remain; later audits check the same checkpoints without retraining. Muon uses the approved process-local non-optimizer logger shim and local_repo_path test adapter. MuonClip uses the pinned callback qk_clip_tau rather than the stale shell argument. No other-model, multi-GPU, performance or task-wide claim. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | muonclip (tiny Llama); source: 32a9372074e1173d818279bdcbccc05d4dabc28a | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Separate Muon, Megatron Muon and recovery are not covered. |

<a id="examples-train-tuners-adalora"></a>

## AdaLoRA efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adalora)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | CUDA-13: Qwen2.5-1.5B-Instruct FP32 AdaLoRA, init_r=4/target_r=2/alpha=4 on q/v, batch 1, sequence length 64, dropout 0; paired with independent native Torch references; three seeds × three steps, all 1,182 metrics per seed passed (atol=0.002, rtol=0.01). | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the recorded 585e measurement snapshot, e94112c core, ms-swift 4.5.2, Qwen2.5-1.5B FP32, the fixed six-row dataset and three seeds × three steps. The later e7b0559 downstream HEAD has different training-protocol.json and run_adalora_cuda.py files and is not covered by this run. Other models, precisions, step counts, launch modes and task-wide official AdaLoRA CUDA support remain unverified. This bounded record does not promote the task-level CUDA claim in scope.json. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-adapter"></a>

## adapter efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adapter)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Historical Swift Adapter/LLaMAPro configurations; separately, eight bounded downstream Qwen2-0.5B FP32 Adapter activation, save and fresh CUDA reload runs (188171.142) | Bounded downstream validation passed; historical results retained, complete official configuration pending | [188171.142 evidence and limits](cuda-evidence/adapter-mro67-188171-142.md) · [portable test sources](../tools/cuda_validation/adapter_mro67/README.md) | Does not cover the unchanged upstream Swift Adapter suite, other models, precisions or devices, or a complete formal 151-task row; prior failures remain. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-boft"></a>

## boft efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/boft)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Reconciled 2026-11-09: BOFT public Trainer numerical parity and C++ device guard (161535.155 / .174 / .184). Only the configurations named in the receipts. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | No whole-directory support promotion. Model, precision, backend, length and retained-failure limitations are recorded per receipt. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-bone"></a>

## bone efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/bone)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32 public BoNE completes3 steps with48 trainable BoNE tensors updated each step, frozen base unchanged and fresh-process adapter hash equality. A separate new CUDA single-projection BoNE gradient/update/freeze/save-reload regression passes with zero fallback. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Pytest is a tiny single-projection BoNE API regression, not an original official node or full Qwen trajectory comparison. Qwen training/fresh-process reload have separate real evidence. Legacy gradient_l2_by_step stores tensor absolute maxima, notL2.154430 pin failure is retained. Task-only protocol correction does not promote the current global pin, other models, precision or multi-GPU support. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-dora"></a>

## DoRA efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/dora)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | A bounded deterministic public-SFT configuration passed; the original default-dropout trajectory failure is retained separately. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the reported tiny LLaMA, FP32, rank/alpha, q/v, 8 steps, RTX 4090/CUDA 13, Jittor/compat 2.0.2 and lora_dropout=0.0. Cross-runtime parity with Swift default 0.05 remains failed; a shared seed does not guarantee identical stochastic masks. This representative configuration does not grant task-wide CUDA support or support for other models/precisions. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-galore"></a>

## GaLore efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/galore)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Accepted Qwen2-0.5B FP32 non-quantized GaLore training and optimizer protocol for two steps on one RTX 4090. Liger invocation, quantized/low-precision/multi-GPU modes remain unverified. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the recorded model, FP32, one GPU, rank 8 and non-quantized mode. Q-GaLore, FP16/BF16, multi-GPU, performance/convergence and Liger invocation are unverified; this does not establish full-task or general CUDA support. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | galore (tiny Llama / BF16); source: 32a9372074e1173d818279bdcbccc05d4dabc28a | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | Separate Muon, Megatron Muon and recovery are not covered. |

<a id="examples-train-tuners-lisa"></a>

## lisa efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lisa)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32 seed42 public LISA for three steps: two active layers switch each step, inactive layers unchanged, fallback0. Retained2361 fields pass the user-approved parameter gate0.02; original five failures at0.005 remain. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | User-approved post-hoc protocol review of retained results, not an implementation fix or retraining. Original Slurm FAILED and strict failures remain. Limited to seed42/three steps, not three seeds, other models, precisions, resume, multi-GPU, performance or the current global507742d pin. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-llamapro"></a>

## llamapro efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/llamapro)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32 public LLaMAPro adds two blocks to26 layers for three steps.288 old-block hashes remain unchanged; both new blocks receive gradients and updates. A fresh process reloads the adapter and generates four results. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the short-row candidate with actual corefa124/compatf829, not declared507742d. Training-jobFAILED is retained after a wrapper adapter-path check; independent reload passed without retraining.9/12 and10/12 new-block parameters changed, not every parameter. No quality, cross-backend parity, other-model, performance or multi-GPU claim. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-longlora"></a>

## longlora efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/longlora)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-lora-ga"></a>

## lora-ga efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora-ga)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32 LoRA-GA:168 weight-gradient initialized layers,336 factors updated over three SGD steps; new checkpoint-factor comparison and fresh-process CUDA inference pytest passes. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | New downstream regression, not an unchanged official node. Pinned507 uses full SVD with q truncation and ignores niter; only Vh orientation is repaired, with no PyTorch randomized-factor equivalence claim. Weight gradients only, no bias coverage. Three SGD steps/four local rows; no quality, performance, multi-GPU or default-optimizer claim. Original155067 path failure retained; supplemental pytest reuses checkpoint without retraining. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-neftune"></a>

## neftune efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/neftune)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Single-GPU local FP32 NeFTune three-step public Swift regression. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Fixed fixture and FP32 configuration only. The earlier same-noise comparison is a separate record. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-olora"></a>

## olora efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/olora)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Public OLoRA initialization,three FP32 updates and fresh-process saved-adapter reload pass the original1e-4 gate; actual maximum logit error8.10623e-5. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | New downstream regression,not an unchanged upstream specialized case. ExistingQwen2-.5B/four-rowFP32 profile only. Suite exits1 because PiSSA fails; OLoRA node independently passes. PiSSA remains under review,original-gate failure and later relaxed conditional pass stay separate. No quality/performance/multi-GPU claim. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-pissa"></a>

## pissa efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/pissa)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | PiSSA public initialization/three updates and saved conversion; real fresh CUDA load/forward pytest passes the explicitly approved conversion-equivalence protocol. Original maxabs1e-4 failure retained. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | New downstream conversion-equivalence regression reusing an existing checkpoint without retraining. Explicit human-approved protocol does not overwrite original maxabs1e-4 failure. ExistingQwen2-.5B/four-rowFP32 only; no quality/performance/multi-GPU claim. Execution used9e117 checkout with three task files overlaid and exact hashes recorded, not a clean c56 checkout claim. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-reft"></a>

## reft efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-tuners-unsloth"></a>

## unsloth efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/unsloth)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-grpo-internal-gspo-sh"></a>

## GSPO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/gspo.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-grpo-internal-rloo-sh"></a>

## RLOO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/rloo.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-grpo-internal-reinforce-plus-plus-sh"></a>

## REINFORCE++ training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/reinforce_plus_plus.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-grpo-internal-sapo-sh"></a>

## SAPO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/sapo.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-grpo-internal-fipo-sh"></a>

## FIPO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/fipo.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-grpo-internal-chord-sh"></a>

## CHORD training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/chord.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-grpo-internal-real-sh"></a>

## REAL training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/real.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-all-to-all"></a>

## All-to-all parallel training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/all_to_all)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-multi-gpu"></a>

## Multi-GPU distributed training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-gpu)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Multi-GPU distributed training; passing configuration at the recorded model, precision and source revision. Exact inputs and evidence hashes are retained in this record.; Reconciled 2026-11-09: DDP-DEVICE-MAP (161183.176). Only the configurations named in the receipts. | Validation passed | [Configuration and evidence hashes](../support/accepted-configurations.json) | Limited to the model, precision, device and source revision in the retained evidence. Other configurations and the complete official test suite at the current pin are not accepted by this record.; No whole-directory support promotion. Model, precision, backend, length and retained-failure limitations are recorded per receipt. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | fsdp-sharded (tiny SFT / FSDP2 / SHARDED_STATE_DICT); source: ae5561a0656ee5e3c985784eb0883f8f0b863ca9 | Direct reuse; new-repository tests pending | [Reuse scope, source revisions and evidence index](../support/ascend-direct-reuse.json) | This run saved no checkpoint. Sharded restore, cross-world-size restore and multi-node runs remain separate. |

<a id="examples-train-multi-node"></a>

## Multi-node distributed training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-train-sequence-parallel"></a>

## Sequence-parallel training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron"></a>

## Megatron supervised fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-dense"></a>

## Megatron dense-model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/dense)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-embedding"></a>

## Megatron embedding training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/embedding)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-export"></a>

## Megatron checkpoint conversion

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/export)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-fp8"></a>

## Megatron FP8 training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-grpo"></a>

## Megatron GRPO training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-lora"></a>

## Megatron LoRA fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-mcore-bridge"></a>

## Megatron Bridge full and LoRA fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/mcore_bridge)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-moe"></a>

## Megatron MoE training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-multimodal"></a>

## Megatron multimodal training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-reranker"></a>

## Megatron reranker training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/reranker)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-seq-cls"></a>

## Megatron sequence-classification training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/seq_cls)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-rlhf-dpo"></a>

## Megatron DPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/dpo)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-rlhf-gkd"></a>

## Megatron GKD knowledge distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/gkd)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-rlhf-kto"></a>

## Megatron KTO preference optimization

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/kto)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-rlhf-rm"></a>

## Megatron Reward-model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/rm)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-ray-gkd"></a>

## Ray-orchestrated Megatron GKD distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/gkd)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-ray-grpo"></a>

## Ray-orchestrated Megatron GRPO training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-pretrain-sh"></a>

## Megatron pretraining

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/pretrain.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-base-to-chat-sh"></a>

## Megatron base-to-chat fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/base_to_chat.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-long-text-sh"></a>

## Megatron long-context training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/long_text.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-muon-sh"></a>

## Megatron Muon optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/muon.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-grpo-sapo-sh"></a>

## Megatron SAPO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/sapo.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-grpo-real-sh"></a>

## Megatron REAL training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/real.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-notebook-qwen2-5-self-cognition"></a>

## Self-cognition fine-tuning notebooks

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-notebook-qwen2-5-vl-grounding"></a>

## Visual grounding notebook

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-vl-grounding)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-notebook-qwen2vl-ocr"></a>

## OCR notebooks

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-megatron-benchmark"></a>

## Megatron training benchmarks

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/benchmark)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-deepseek-ocr"></a>

## DeepSeek-OCR model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-deepseek-vl2"></a>

## DeepSeek-VL2 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_vl2)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-gemma4"></a>

## Gemma 4 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-glm-4-6v"></a>

## GLM-4.6V model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/glm-4.6v)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-gpt-oss"></a>

## GPT-OSS model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gpt_oss)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-hunyuan-ocr"></a>

## Hunyuan-OCR model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/hunyuan_ocr)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-internvl3"></a>

## InternVL3 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/internvl3)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-keye"></a>

## Keye model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/keye)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-llama4"></a>

## Llama 4 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/llama4)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-minicpmv"></a>

## MiniCPM-V model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/minicpmv)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-nemotron"></a>

## Nemotron model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/nemotron)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-ovis2"></a>

## Ovis2 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/ovis2)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-paddle-ocr"></a>

## PaddleOCR model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/paddle_ocr)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-qwen3-5"></a>

## Qwen3.5 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-qwen3-next"></a>

## Qwen3-Next model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_next)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-qwen3-omni"></a>

## Qwen3-Omni model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_omni)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-qwen3-tts"></a>

## Qwen3-TTS model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-models-qwen3-vl"></a>

## Qwen3-VL model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="execution-results"></a>

## Execution summaries

Host contracts: 835 passed, 13 skipped.

No official candidate execution is registered.
