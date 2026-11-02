# Feature and hardware support

[中文](support.md) · [English](support.en.md)

## Unit tests and current acceptance

Recorded Jittor official-test runs: 0; fully passed node/hardware combinations: 0. These are recorded executions, not automatic numerical acceptance. Native PyTorch-only smoke and historical runs do not count as current Jittor runs.

[Test scope and reproducible commands](testing.en.md) · `python tools/run_host_tests.py`

Host contracts: 50 passed, 0 skipped; no numerical/device acceptance.

## Acceptance criteria

**Unverified** means no matching evidence, or evidence lacks the required depth; it does not mean unsupported. Host tests validate fixtures, adapters and tooling only. A bounded accepted cell covers only its recorded nodes and assertions: it is not automatically L2 or L3.

| Level | Required evidence |
|---|---|
| L1: runs | Real official API completes without errors; import success alone is insufficient. No numerical-equivalence claim. |
| L2: numerical parity | Independent native PyTorch environment; same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare outputs/logits/loss and every relevant input and parameter gradient, including None/zero/NaN/Inf masks. Declare dtype-specific atol/rtol before execution; equality is not necessarily bitwise. |
| L3: training/state parity | Multiple steps: loss, parameters and optimizer-state trajectories; checkpoint save/restore where claimed. |
| L4: performance acceptance | Synchronize execution, use realistic declared sizes, compare speed and peak memory against an independent baseline with a declared acceptance threshold; timing alone does not qualify. |

Every applicable level requires actual per-node tensor placement on the declared physical device and zero fallback. A parent-process probe is not worker/node proof. CPU, CUDA, ROCm and Ascend results are independent; one board/dtype/model does not accept an entire family. Inference or non-differentiable features may mark backward not applicable only with a specific reason.

Status meanings: **supported** is bounded by linked evidence; **partial** has explicit limits; **unsupported** requires a known incompatibility; **blocked** describes a recorded prerequisite or unresolved failure, not a pass (retain unverified/limitations until resolved); **not applicable** requires a reason. L1–L4 are acceptance definitions, not newly awarded badges.

Rows below are original test modules and executable official scripts/CLI entries. Required assets and dependencies follow the pinned source. A module row does not assert every parameterized node passed.

## Official tests

| Test / script and original path | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/app/test_app.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/app/test_app.py) | unverified | unverified | unverified | unverified |
| [tests/deploy/test_dataset.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py) | unverified | unverified | unverified | unverified |
| [tests/deploy/test_logprobs.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py) | unverified | unverified | unverified | unverified |
| [tests/eval/test_eval.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/eval/test_eval.py) | unverified | unverified | unverified | unverified |
| [tests/export/test_quant.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py) | unverified | unverified | unverified | unverified |
| [tests/general/test_arch.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_arch.py) | unverified | unverified | unverified | unverified |
| [tests/general/test_data_preprocess.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py) | unverified | unverified | unverified | unverified |
| [tests/general/test_dataset.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_dataset.py) | unverified | unverified | unverified | unverified |
| [tests/general/test_gemma3_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_gemma3_template.py) | unverified | unverified | unverified | unverified |
| [tests/general/test_model.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_model.py) | unverified | unverified | unverified | unverified |
| [tests/general/test_optional_template_dependencies.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_optional_template_dependencies.py) | unverified | unverified | unverified | unverified |
| [tests/general/test_sampler_engine_kwargs.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_sampler_engine_kwargs.py) | unverified | unverified | unverified | unverified |
| [tests/general/test_stream.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_stream.py) | unverified | unverified | unverified | unverified |
| [tests/general/test_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_template.py) | unverified | unverified | unverified | unverified |
| [tests/general/test_template_meta.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_template_meta.py) | unverified | unverified | unverified | unverified |
| [tests/hub/test_check_model.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/hub/test_check_model.py) | unverified | unverified | unverified | unverified |
| [tests/infer/test_agent.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_agent.py) | unverified | unverified | unverified | unverified |
| [tests/infer/test_infer.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer.py) | unverified | unverified | unverified | unverified |
| [tests/infer/test_infer_engine.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine.py) | unverified | unverified | unverified | unverified |
| [tests/infer/test_infer_engine_limits.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py) | unverified | unverified | unverified | unverified |
| [tests/infer/test_logprobs.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_logprobs.py) | unverified | unverified | unverified | unverified |
| [tests/infer/test_main.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py) | unverified | unverified | unverified | unverified |
| [tests/infer/test_max_memory.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_max_memory.py) | unverified | unverified | unverified | unverified |
| [tests/infer/test_mllm.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_mllm.py) | unverified | unverified | unverified | unverified |
| [tests/infer/test_sglang.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_sglang.py) | unverified | unverified | unverified | unverified |
| [tests/infer/test_transformers_engine.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py) | unverified | unverified | unverified | unverified |
| [tests/llm/test_custom.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_custom.py) | unverified | unverified | unverified | unverified |
| [tests/llm/test_dataset.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_dataset.py) | unverified | unverified | unverified | unverified |
| [tests/llm/test_ollama_export.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_ollama_export.py) | unverified | unverified | unverified | unverified |
| [tests/llm/test_run.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_run.py) | unverified | unverified | unverified | unverified |
| [tests/llm/test_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_template.py) | unverified | unverified | unverified | unverified |
| [tests/llm/test_utils.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_utils.py) | unverified | unverified | unverified | unverified |
| [tests/llm/test_web_ui.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_web_ui.py) | unverified | unverified | unverified | unverified |
| [tests/loss_scale/test_ignore_think_prefix.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/loss_scale/test_ignore_think_prefix.py) | unverified | unverified | unverified | unverified |
| [tests/megatron/export/test_export.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/export/test_export.py) | unverified | unverified | unverified | unverified |
| [tests/megatron/test_embedding.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_embedding.py) | unverified | unverified | unverified | unverified |
| [tests/megatron/test_export.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_export.py) | unverified | unverified | unverified | unverified |
| [tests/megatron/test_gkd.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_gkd.py) | unverified | unverified | unverified | unverified |
| [tests/megatron/test_grpo.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_grpo.py) | unverified | unverified | unverified | unverified |
| [tests/megatron/test_kto.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_kto.py) | unverified | unverified | unverified | unverified |
| [tests/megatron/test_lora.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_lora.py) | unverified | unverified | unverified | unverified |
| [tests/megatron/test_megatron_args.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_megatron_args.py) | unverified | unverified | unverified | unverified |
| [tests/megatron/test_opsd.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_opsd.py) | unverified | unverified | unverified | unverified |
| [tests/megatron/test_ray_gkd.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py) | unverified | unverified | unverified | unverified |
| [tests/megatron/test_rlhf.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_rlhf.py) | unverified | unverified | unverified | unverified |
| [tests/megatron/test_train.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_train.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_flash_attn.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/models/test_flash_attn.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_llm.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/models/test_llm.py) | unverified | unverified | unverified | unverified |
| [tests/models/test_mllm.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/models/test_mllm.py) | unverified | unverified | unverified | unverified |
| [tests/sample/test_client.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/sample/test_client.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_cls.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_cls.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_lmdeploy_vlm.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_lmdeploy_vlm.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_mm_processor_align.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_mm_processor_align.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_padding_side.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_padding_side.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_rlhf_loss.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_template/test_agent.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_agent.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_template/test_audio.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_audio.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_template/test_deepseek_v4_flash.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_deepseek_v4_flash.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_template/test_gene.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_gene.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_template/test_kimi_k3.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_kimi_k3.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_template/test_llm.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_template/test_muse_glimmer.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_muse_glimmer.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_template/test_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_template.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_template/test_tool.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_tool.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_template/test_video.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_video.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_template/test_vision.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) | unverified | unverified | unverified | unverified |
| [tests/test_align/test_vllm_vlm.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py) | unverified | unverified | unverified | unverified |
| [tests/test_utils.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_utils.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_channel.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_channel.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_cls.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_cls.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_embedding.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_embedding.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_export_cached_dataset.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_export_cached_dataset.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_freeze.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_gkd.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_gkd.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_grounding.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_grounding.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_grpo.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_grpo.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_kto.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_kto.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_liger.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_liger.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_multilabel.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_multilabel.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_opsd.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_opsd.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_packing.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_packing.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_ppo.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_ppo.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_pt.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_resume_from_checkpoint.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_resume_from_checkpoint.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_rlhf.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlhf.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_rlsd_reweight.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_sample.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sample.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_sdar_loss.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_sft.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_train_eval.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_train_eval.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_vit_lr.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vit_lr.py) | unverified | unverified | unverified | unverified |
| [tests/train/test_vllm_importance_sampling_basic.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py) | unverified | unverified | unverified | unverified |
| [tests/tuners/test_extra_state_dict.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_extra_state_dict.py) | unverified | unverified | unverified | unverified |
| [tests/tuners/test_merged_linear.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_merged_linear.py) | unverified | unverified | unverified | unverified |
| [tests/tuners/test_neft.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_neft.py) | unverified | unverified | unverified | unverified |
| [tests/tuners/test_peft.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_peft.py) | unverified | unverified | unverified | unverified |
| [tests/tuners/test_scetuning.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_scetuning.py) | unverified | unverified | unverified | unverified |
| [tests/tuners/test_swift_base.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | unverified | unverified | unverified | unverified |
| [tests/tuners/test_swift_device_map.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_device_map.py) | unverified | unverified | unverified | unverified |
| [tests/tuners/test_swift_restuning.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_restuning.py) | unverified | unverified | unverified | unverified |
| [tests/utils/test_assemble_teacher_topk_logprobs.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py) | unverified | unverified | unverified | unverified |
| [tests/utils/test_async_rewards.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py) | unverified | unverified | unverified | unverified |
| [tests/utils/test_file_utils.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_file_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils/test_hub_utils.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_hub_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils/test_io_utils.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_io_utils.py) | unverified | unverified | unverified | unverified |
| [tests/utils/test_max_reserved_memory.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py) | unverified | unverified | unverified | unverified |
| [tests/utils/test_multi_teacher.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py) | unverified | unverified | unverified | unverified |
| [tests/utils/test_rewards.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py) | unverified | unverified | unverified | unverified |
| [tests/utils/test_split_str_parts_by.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_split_str_parts_by.py) | unverified | unverified | unverified | unverified |
| [tests/utils/test_teacher_advantage.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py) | unverified | unverified | unverified | unverified |
| [tests/utils/test_torch_utils.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_torch_utils.py) | unverified | unverified | unverified | unverified |

## Official examples and CLI

| Test / script and original path | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [swift/cli/_megatron/export.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/export.py) | unverified | unverified | unverified | unverified |
| [swift/cli/_megatron/pt.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/pt.py) | unverified | unverified | unverified | unverified |
| [swift/cli/_megatron/rlhf.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/rlhf.py) | unverified | unverified | unverified | unverified |
| [swift/cli/_megatron/sft.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/sft.py) | unverified | unverified | unverified | unverified |
| [swift/cli/app.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/app.py) | unverified | unverified | unverified | unverified |
| [swift/cli/deploy.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/deploy.py) | unverified | unverified | unverified | unverified |
| [swift/cli/eval.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/eval.py) | unverified | unverified | unverified | unverified |
| [swift/cli/export.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/export.py) | unverified | unverified | unverified | unverified |
| [swift/cli/infer.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/infer.py) | unverified | unverified | unverified | unverified |
| [swift/cli/merge_lora.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/merge_lora.py) | unverified | unverified | unverified | unverified |
| [swift/cli/pt.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/pt.py) | unverified | unverified | unverified | unverified |
| [swift/cli/rlhf.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rlhf.py) | unverified | unverified | unverified | unverified |
| [swift/cli/rollout.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rollout.py) | unverified | unverified | unverified | unverified |
| [swift/cli/sample.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sample.py) | unverified | unverified | unverified | unverified |
| [swift/cli/sft.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sft.py) | unverified | unverified | unverified | unverified |
| [swift/cli/web_ui.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/web_ui.py) | unverified | unverified | unverified | unverified |
