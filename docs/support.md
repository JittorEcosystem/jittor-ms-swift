# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

已记录 Jittor 官方测试运行：0 份；完整通过的节点/硬件组合：0 个。这是执行记录，不自动等于数值验收；原生 PyTorch 烟测和历史运行不计入当前 Jittor 运行。

[测试范围与复现命令](testing.md) · `python tools/run_host_tests.py`

主机契约：50 通过、0 跳过；不代表数值或设备验收。

## 验收标准

**未验证（待验收）**表示没有匹配证据，或已有证据深度不足，不等于不支持。主机测试只验证 fixture、适配逻辑和工具。已有有限验收只覆盖记录中的节点及断言，不自动授予 L2/L3。

| 层次 | 所需证据 |
|---|---|
| L1：能运行 | 真实官方 API 无错误执行；仅导入成功不够，不声明数值一致。 |
| L2：数值对齐 | 独立原生 PyTorch 环境；上游版本、checkpoint、全部参数与 buffers、输入、seed、dtype、device 一致。对比输出/logits/loss，以及所有相关输入梯度和参数梯度，包含 None/零/NaN/Inf 掩码。运行前声明各 dtype 的 atol/rtol，不要求逐位相同。 |
| L3：训练/状态对齐 | 多步 loss、参数和优化器状态轨迹；声明 checkpoint 能力时还需保存与恢复验收。 |
| L4：性能验收 | 同步执行，使用明确的真实规模，与独立基线比较速度及峰值内存，并声明验收阈值；仅输出耗时不算验收。 |

每个适用层次都要求节点实际张量位于声明的真实设备，并且零 fallback；父进程探针不能证明 worker 或测试节点。CPU、CUDA、ROCm、Ascend 分别验收，一张卡、一个 dtype 或模型不能代表整个家族。推理或不可微功能的 backward 可标不适用，但必须说明具体原因。

状态含义：**已验收**受链接证据范围限制；**部分**必须说明限制；**不支持**需有已知不兼容依据；**阻塞**表示记录中的前置条件或未解决失败，不是通过（解决前保留待验收并说明限制）；**不适用**必须说明原因。L1–L4 是验收定义，不是本次新增的通过徽章。

以下仅列原始测试模块与可执行的官方脚本/CLI 入口。所需资源与依赖以固定来源为准；模块行不表示所有参数化节点均通过。

## 官方测试

| 测试 / 脚本及原始路径 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/app/test_app.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/app/test_app.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/deploy/test_dataset.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/deploy/test_logprobs.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/eval/test_eval.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/eval/test_eval.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/export/test_quant.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/general/test_arch.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_arch.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/general/test_data_preprocess.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/general/test_dataset.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_dataset.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/general/test_gemma3_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_gemma3_template.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/general/test_model.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_model.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/general/test_optional_template_dependencies.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_optional_template_dependencies.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/general/test_sampler_engine_kwargs.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_sampler_engine_kwargs.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/general/test_stream.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_stream.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/general/test_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_template.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/general/test_template_meta.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_template_meta.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/hub/test_check_model.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/hub/test_check_model.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/infer/test_agent.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_agent.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/infer/test_infer.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/infer/test_infer_engine.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/infer/test_infer_engine_limits.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/infer/test_logprobs.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_logprobs.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/infer/test_main.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/infer/test_max_memory.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_max_memory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/infer/test_mllm.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/infer/test_sglang.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_sglang.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/infer/test_transformers_engine.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/llm/test_custom.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_custom.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/llm/test_dataset.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_dataset.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/llm/test_ollama_export.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_ollama_export.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/llm/test_run.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_run.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/llm/test_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_template.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/llm/test_utils.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/llm/test_web_ui.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_web_ui.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/loss_scale/test_ignore_think_prefix.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/loss_scale/test_ignore_think_prefix.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/megatron/export/test_export.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/export/test_export.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/megatron/test_embedding.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_embedding.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/megatron/test_export.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_export.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/megatron/test_gkd.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_gkd.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/megatron/test_grpo.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_grpo.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/megatron/test_kto.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_kto.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/megatron/test_lora.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_lora.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/megatron/test_megatron_args.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_megatron_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/megatron/test_opsd.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_opsd.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/megatron/test_ray_gkd.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/megatron/test_rlhf.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_rlhf.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/megatron/test_train.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_train.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/models/test_flash_attn.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/models/test_flash_attn.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/models/test_llm.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/models/test_llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/models/test_mllm.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/models/test_mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/sample/test_client.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/sample/test_client.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_cls.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_cls.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_lmdeploy_vlm.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_lmdeploy_vlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_mm_processor_align.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_mm_processor_align.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_padding_side.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_padding_side.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_rlhf_loss.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_template/test_agent.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_agent.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_template/test_audio.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_audio.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_template/test_deepseek_v4_flash.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_deepseek_v4_flash.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_template/test_gene.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_gene.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_template/test_kimi_k3.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_kimi_k3.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_template/test_llm.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_template/test_muse_glimmer.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_muse_glimmer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_template/test_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_template.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_template/test_tool.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_tool.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_template/test_video.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_video.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_template/test_vision.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_align/test_vllm_vlm.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/test_utils.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_channel.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_channel.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_cls.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_cls.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_embedding.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_embedding.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_export_cached_dataset.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_export_cached_dataset.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_freeze.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_gkd.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_gkd.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_grounding.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_grounding.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_grpo.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_grpo.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_kto.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_kto.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_liger.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_liger.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_multilabel.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_multilabel.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_opsd.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_opsd.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_packing.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_packing.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_ppo.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_ppo.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_pt.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_resume_from_checkpoint.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_resume_from_checkpoint.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_rlhf.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlhf.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_rlsd_reweight.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_sample.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sample.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_sdar_loss.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_sft.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_train_eval.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_train_eval.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_vit_lr.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vit_lr.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/train/test_vllm_importance_sampling_basic.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/tuners/test_extra_state_dict.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_extra_state_dict.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/tuners/test_merged_linear.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_merged_linear.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/tuners/test_neft.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_neft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/tuners/test_peft.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_peft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/tuners/test_scetuning.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_scetuning.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/tuners/test_swift_base.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/tuners/test_swift_device_map.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_device_map.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/tuners/test_swift_restuning.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_restuning.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/utils/test_assemble_teacher_topk_logprobs.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/utils/test_async_rewards.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/utils/test_file_utils.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_file_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/utils/test_hub_utils.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_hub_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/utils/test_io_utils.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_io_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/utils/test_max_reserved_memory.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/utils/test_multi_teacher.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/utils/test_rewards.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/utils/test_split_str_parts_by.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_split_str_parts_by.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/utils/test_teacher_advantage.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tests/utils/test_torch_utils.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_torch_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |

## 官方示例与 CLI

| 测试 / 脚本及原始路径 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [swift/cli/_megatron/export.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/export.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/_megatron/pt.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/pt.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/_megatron/rlhf.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/rlhf.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/_megatron/sft.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/sft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/app.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/app.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/deploy.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/deploy.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/eval.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/eval.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/export.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/export.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/infer.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/infer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/merge_lora.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/merge_lora.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/pt.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/pt.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/rlhf.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rlhf.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/rollout.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rollout.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/sample.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sample.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/sft.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [swift/cli/web_ui.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/web_ui.py) | 待验收 | 待验收 | 待验收 | 待验收 |
