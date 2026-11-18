# 验证记录

[中文](validation.md) · [English](validation.en.md)

单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## 单测

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU / host | 25 个选定官方节点 | 部分验证 | 执行证据待公开 | 其他官方节点 |
| NVIDIA / CUDA | 51 个选定 L1 节点 | 部分验证 | 执行证据待公开 | 其他官方节点及当前默认固定版本 |
| AMD / ROCm | — | 未验证 | — | 尚无选定节点 |
| Ascend | — | 未验证 | — | 尚无选定节点 |

| 测试场景 | 选定节点数 | 设备记录 |
|---|---:|---|
| `tests/general/test_data_preprocess.py` | 7 | CPU / host |
| `tests/infer/test_infer_engine_limits.py` | 3 | CPU / host |
| `tests/infer/test_transformers_engine.py` | 3 | NVIDIA / CUDA |
| `tests/megatron/test_ray_gkd.py` | 8 | CPU / host |
| `tests/megatron/test_ray_gkd.py` | 5 | NVIDIA / CUDA |
| `tests/test_align/test_rlhf_loss.py` | 4 | NVIDIA / CUDA |
| `tests/train/test_pt.py`<br>`tests/train/test_rlsd_reweight.py`<br>`tests/train/test_sdar_loss.py`<br>`tests/train/test_sft.py`<br>`tests/train/test_vllm_importance_sampling_basic.py` | 34 | NVIDIA / CUDA |
| `tests/utils/test_assemble_teacher_topk_logprobs.py`<br>`tests/utils/test_max_reserved_memory.py` | 7 | CPU / host |
| `tests/utils/test_multi_teacher.py`<br>`tests/utils/test_teacher_advantage.py` | 5 | NVIDIA / CUDA |

| 配置 / 设备 | 选择依据与复现命令 | 状态 / 限制 |
|---|---|---|
| 选定官方主机节点 / CPU | 上游官方原测试；逐节点完整复现命令待核实。见[测试说明](testing.md)。 | 部分验证; 执行证据待公开 |
| 选定官方节点 / NVIDIA CUDA | 上游官方原测试；适用时核对设备驻留及独立原生参考；逐节点完整复现命令待核实。见[测试说明](testing.md)。 | L1 51, L2 45, L3 0, L4 15; 等级有交集；公开执行证据待补 |

参数化用例按去重后的实际收集节点计数；等级有交集，L4 为配套性能对照。历史限定结果不证明当前默认固定版本通过。

[上游源码索引](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests)（源码，非运行证据）· [执行摘要](#unit-execution-summaries) · [测试说明](testing.md)

<a id="unit-execution-summaries"></a>

### 执行摘要

<a id="unit-execution-general"></a>

#### 消息预处理

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/general/test_data_preprocess.py`。

选定 CPU/主机：7；CUDA L1/L2/L3/L4：0/0/0/0。公开执行证据及精确复现命令待补；源码链接不作为执行证据。

<a id="unit-execution-infer"></a>

#### 推理与请求限制

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/infer/test_infer_engine_limits.py; tests/infer/test_transformers_engine.py`。

选定 CPU/主机：3；CUDA L1/L2/L3/L4：3/0/0/0。公开执行证据及精确复现命令待补；源码链接不作为执行证据。

<a id="unit-execution-megatron"></a>

#### 教师输出与调度

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/megatron/test_ray_gkd.py`。

选定 CPU/主机：8；CUDA L1/L2/L3/L4：5/5/0/3。公开执行证据及精确复现命令待补；源码链接不作为执行证据。

<a id="unit-execution-align"></a>

#### 对齐损失

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/test_align/test_rlhf_loss.py`。

选定 CPU/主机：0；CUDA L1/L2/L3/L4：4/4/0/0。公开执行证据及精确复现命令待补；源码链接不作为执行证据。

<a id="unit-execution-train"></a>

#### 训练、损失与采样

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/train/test_pt.py; tests/train/test_rlsd_reweight.py; tests/train/test_sdar_loss.py; tests/train/test_sft.py; tests/train/test_vllm_importance_sampling_basic.py`。

选定 CPU/主机：0；CUDA L1/L2/L3/L4：34/31/0/7。公开执行证据及精确复现命令待补；源码链接不作为执行证据。

<a id="unit-execution-utils"></a>

#### 工具计算

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/utils/test_assemble_teacher_topk_logprobs.py; tests/utils/test_max_reserved_memory.py; tests/utils/test_multi_teacher.py; tests/utils/test_teacher_advantage.py`。

选定 CPU/主机：7；CUDA L1/L2/L3/L4：5/5/0/5。公开执行证据及精确复现命令待补；源码链接不作为执行证据。

<a id="examples-train-tuners-lora"></a>

## LoRA 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | synthetic tiny Llama FP32, Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 2 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-full"></a>

## 全参数微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | synthetic tiny Llama FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full) | 历史复用需按本仓重新核验。 |

<a id="examples-train-qlora"></a>

## 量化 LoRA 微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B NF4; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-qlora) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo"></a>

## GRPO 强化学习

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-grpo) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-grpo) | 历史复用需按本仓重新核验。 |

<a id="examples-train-rlhf-dpo"></a>

## DPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/dpo)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-dpo) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-dpo) | 历史复用需按本仓重新核验。 |

<a id="examples-train-rlhf-rm"></a>

## 奖励模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/rm)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-rm) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-rm) | 历史复用需按本仓重新核验。 |

<a id="examples-train-rlhf-ppo"></a>

## PPO 强化学习

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-ppo) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-ppo) | 历史复用需按本仓重新核验。 |

<a id="examples-train-rlhf-gkd"></a>

## GKD 知识蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-gkd) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-gkd) | 历史复用需按本仓重新核验。 |

<a id="examples-infer"></a>

## 语言模型推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | TinyLlama; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer) | 历史复用需按本仓重新核验。 |

<a id="examples-infer-vllm"></a>

## vLLM 推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-deploy"></a>

## 模型服务部署

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-export-merge-lora-sh"></a>

## LoRA 权重合并

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/merge_lora.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-export-merge-lora-sh) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-export-merge-lora-sh) | 历史复用需按本仓重新核验。 |

<a id="examples-eval-llm"></a>

## 语言模型评估

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-pretrain"></a>

## 持续预训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/pretrain)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-pretrain) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-pretrain) | 历史复用需按本仓重新核验。 |

<a id="examples-train-multimodal"></a>

## 多模态联合微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-base-to-chat"></a>

## 基础模型对话微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/base_to_chat)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-base-to-chat) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-infer-transformers"></a>

## Transformers 推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-1.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-transformers) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-transformers) | 历史复用需按本仓重新核验。 |

<a id="examples-infer-sglang"></a>

## SGLang 推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-infer-lmdeploy"></a>

## LMDeploy 推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-deploy-lora"></a>

## LoRA 服务部署

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | synthetic tiny Llama FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 回归失败 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-lora) | 最新适配回归失败；旧版保留既有结果及失败，不提升通过状态。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-app"></a>

## 交互式应用

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/app)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-export-quantize"></a>

## 模型量化导出

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-rlhf-opsd"></a>

## OPSD 在线策略蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/opsd)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 已测配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-opsd) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-rlhf-cpo-sh"></a>

## CPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/cpo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-cpo-sh) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-cpo-sh) | 历史复用需按本仓重新核验。 |

<a id="examples-train-rlhf-kto-sh"></a>

## KTO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/kto.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-kto-sh) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-kto-sh) | 历史复用需按本仓重新核验。 |

<a id="examples-train-rlhf-mpo-sh"></a>

## MPO 混合偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/mpo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-mpo-sh) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-rlhf-orpo-sh"></a>

## ORPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/orpo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-orpo-sh) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-orpo-sh) | 历史复用需按本仓重新核验。 |

<a id="examples-train-rlhf-simpo-sh"></a>

## SIMPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/simpo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B, Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 2 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-simpo-sh) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-simpo-sh) | 历史复用需按本仓重新核验。 |

<a id="examples-eval-train-eval"></a>

## 训练与评估联动

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/train_eval)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-eval-train-eval) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-eval-eval-url"></a>

## 在线服务评估

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/eval_url)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-eval-vlm"></a>

## 视觉语言模型评估

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/vlm)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-multimodal-rlhf-dpo"></a>

## 多模态 DPO 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/dpo)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-multimodal-rlhf-gkd"></a>

## 多模态 GKD 蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/gkd)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-embedding"></a>

## 向量嵌入模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/embedding)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-embedding) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-reranker"></a>

## 重排序模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-reranker) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-seq-cls"></a>

## 分类与回归训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-seq-cls) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-agent"></a>

## Agent 微调与损失加权

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-think-model"></a>

## 推理模型微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-cached-dataset"></a>

## 缓存数据集训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-cached-dataset) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-early-stop"></a>

## 早停训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/early_stop)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-1.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-early-stop) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-new-special-tokens"></a>

## 新增特殊 token 微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/new_special_tokens)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-new-special-tokens) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-packing"></a>

## 序列打包训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/packing)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-packing) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-packing) | 历史复用需按本仓重新核验。 |

<a id="examples-train-padding-free"></a>

## 无填充训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/padding_free)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 历史通过 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-padding-free) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-padding-free) | 历史复用需按本仓重新核验。 |

<a id="examples-train-predict-with-generate"></a>

## 生成式训练评估

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/predict_with_generate)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-predict-with-generate) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-rft"></a>

## 拒绝采样微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rft)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-streaming"></a>

## 流式数据训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/streaming)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-streaming) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-deploy-agent"></a>

## Agent 服务部署

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/agent)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-deploy-bert"></a>

## BERT 服务部署

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-deploy-embedding"></a>

## 向量嵌入服务

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-deploy-reranker"></a>

## 重排序服务

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-deploy-reward-model"></a>

## 奖励模型服务

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reward_model)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | InternLM2 reward; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-reward-model) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-deploy-seq-cls"></a>

## 序列分类服务

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-flash-attention-3"></a>

## FlashAttention 3 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/flash_attention_3)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-liger"></a>

## Liger 加速训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/liger)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-liger) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-moe"></a>

## MoE 模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/moe)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 历史通过 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-moe) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-plugins"></a>

## 训练插件扩展

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-sampler-distill"></a>

## 蒸馏数据采样

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/distill)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-sampler-sample"></a>

## 模型生成数据采样

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/sample)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-custom"></a>

## 自定义模型、数据集与模板

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-ascend-activation-cpu-offload"></a>

## 激活值 CPU 卸载训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/activation_cpu_offload)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-export-ollama-sh"></a>

## Ollama 模型导出

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/ollama.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-export-push-to-hub-sh"></a>

## 模型发布到 Hub

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/push_to_hub.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-infer-demo-agent-py"></a>

## Agent 推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_agent.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-infer-demo-bert-py"></a>

## BERT 分类推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-infer-demo-embedding-py"></a>

## 向量嵌入推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_embedding.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-infer-demo-grounding-py"></a>

## 视觉定位推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_grounding.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-infer-demo-mllm-py"></a>

## 多模态推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_mllm.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-infer-demo-reranker-py"></a>

## 重排序推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reranker.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-infer-demo-reward-model-py"></a>

## 奖励模型推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reward_model.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | InternLM2 reward; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-demo-reward-model-py) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-infer-demo-vllm-reasoning-parser-py"></a>

## 推理输出解析

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_vllm_reasoning_parser.py)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-multimodal-audio-sh"></a>

## 音频模型微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/audio.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-multimodal-caption-sh"></a>

## 图像描述微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/caption.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-multimodal-grounding-sh"></a>

## 视觉定位微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/grounding.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-multimodal-ocr-sh"></a>

## 文字识别微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/ocr.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-multimodal-video-sh"></a>

## 视频理解微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/video.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-full-dft-sh"></a>

## DFT 动态微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/dft.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full-dft-sh) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-multimodal-rlhf-kto-sh"></a>

## 多模态 KTO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/kto.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-optimizer-muon-sh"></a>

## Muon 优化器训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muon.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muon-sh) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-optimizer-muonclip-sh"></a>

## MuonClip 优化器训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muonclip.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muonclip-sh) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muonclip-sh) | 历史复用需按本仓重新核验。 |

<a id="examples-train-tuners-adalora"></a>

## AdaLoRA 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adalora)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2.5-1.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-adalora) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-adapter"></a>

## adapter 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adapter)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 历史通过 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-adapter) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-boft"></a>

## boft 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/boft)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 已测配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-boft) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-bone"></a>

## bone 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/bone)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-bone) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-dora"></a>

## DoRA 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/dora)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | synthetic tiny Llama FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-dora) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-galore"></a>

## GaLore 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/galore)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B FP32; 源码版本见固定旧版记录 | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-galore) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-galore) | 历史复用需按本仓重新核验。 |

<a id="examples-train-tuners-lisa"></a>

## lisa 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lisa)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lisa) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-llamapro"></a>

## llamapro 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/llamapro)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-llamapro) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-longlora"></a>

## longlora 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/longlora)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-lora-ga"></a>

## lora-ga 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora-ga)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora-ga) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-neftune"></a>

## neftune 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/neftune)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 已测配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-neftune) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-olora"></a>

## olora 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/olora)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-olora) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-pissa"></a>

## pissa 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/pissa)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 固定旧版记录中的选定配置; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | 已测配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-pissa) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-reft"></a>

## reft 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-tuners-unsloth"></a>

## unsloth 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/unsloth)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo-internal-gspo-sh"></a>

## GSPO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/gspo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo-internal-rloo-sh"></a>

## RLOO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/rloo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo-internal-reinforce-plus-plus-sh"></a>

## REINFORCE++ 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/reinforce_plus_plus.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo-internal-sapo-sh"></a>

## SAPO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/sapo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo-internal-fipo-sh"></a>

## FIPO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/fipo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo-internal-chord-sh"></a>

## CHORD 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/chord.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-grpo-internal-real-sh"></a>

## REAL 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/real.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-all-to-all"></a>

## All-to-all 并行训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/all_to_all)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-multi-gpu"></a>

## 多卡分布式训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-gpu)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift 源码版本](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | 历史通过 · 1 配置 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multi-gpu) | 仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 固定旧版记录中的选定配置; 源码版本见固定旧版记录 | 待复验 | [固定旧版公开记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multi-gpu) | 历史复用需按本仓重新核验。 |

<a id="examples-train-multi-node"></a>

## 多机分布式训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-train-sequence-parallel"></a>

## 序列并行训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron"></a>

## Megatron 监督微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-dense"></a>

## Megatron 稠密模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/dense)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-embedding"></a>

## Megatron 向量嵌入训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/embedding)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-export"></a>

## Megatron 权重转换

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/export)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-fp8"></a>

## Megatron FP8 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-grpo"></a>

## Megatron GRPO 强化学习

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-lora"></a>

## Megatron LoRA 微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-mcore-bridge"></a>

## Megatron Bridge 全参及 LoRA 微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/mcore_bridge)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-moe"></a>

## Megatron MoE 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-multimodal"></a>

## Megatron 多模态训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-reranker"></a>

## Megatron 重排序训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/reranker)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-seq-cls"></a>

## Megatron 序列分类训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/seq_cls)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-rlhf-dpo"></a>

## Megatron DPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/dpo)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-rlhf-gkd"></a>

## Megatron GKD 知识蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/gkd)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-rlhf-kto"></a>

## Megatron KTO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/kto)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-rlhf-rm"></a>

## Megatron 奖励模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/rm)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-ray-gkd"></a>

## Ray 调度的 Megatron GKD 蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/gkd)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-ray-grpo"></a>

## Ray 调度的 Megatron GRPO 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-pretrain-sh"></a>

## Megatron 预训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/pretrain.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-base-to-chat-sh"></a>

## Megatron 对话微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/base_to_chat.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-long-text-sh"></a>

## Megatron 长上下文训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/long_text.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-muon-sh"></a>

## Megatron Muon 优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/muon.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-grpo-sapo-sh"></a>

## Megatron SAPO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/sapo.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-grpo-real-sh"></a>

## Megatron REAL 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/real.sh)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-notebook-qwen2-5-self-cognition"></a>

## 自我认知微调 Notebook

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-notebook-qwen2-5-vl-grounding"></a>

## 视觉定位 Notebook

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-vl-grounding)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-notebook-qwen2vl-ocr"></a>

## 文字识别 Notebook

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-megatron-benchmark"></a>

## Megatron 训练测速

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/benchmark)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-deepseek-ocr"></a>

## DeepSeek-OCR 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-deepseek-vl2"></a>

## DeepSeek-VL2 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_vl2)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-gemma4"></a>

## Gemma 4 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-glm-4-6v"></a>

## GLM-4.6V 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/glm-4.6v)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-gpt-oss"></a>

## GPT-OSS 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gpt_oss)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-hunyuan-ocr"></a>

## Hunyuan-OCR 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/hunyuan_ocr)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-internvl3"></a>

## InternVL3 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/internvl3)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-keye"></a>

## Keye 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/keye)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-llama4"></a>

## Llama 4 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/llama4)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-minicpmv"></a>

## MiniCPM-V 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/minicpmv)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-nemotron"></a>

## Nemotron 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/nemotron)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-ovis2"></a>

## Ovis2 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/ovis2)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-paddle-ocr"></a>

## PaddleOCR 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/paddle_ocr)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-qwen3-5"></a>

## Qwen3.5 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-qwen3-next"></a>

## Qwen3-Next 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_next)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-qwen3-omni"></a>

## Qwen3-Omni 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_omni)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-qwen3-tts"></a>

## Qwen3-TTS 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

<a id="examples-models-qwen3-vl"></a>

## Qwen3-VL 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl)

| 设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| NVIDIA / CUDA | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| AMD / ROCm | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |
| Ascend | 尚无已验收选定配置 | 未验证 | — | 不作设备整体通过声明 |

