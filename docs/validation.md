# 验证记录

[中文](validation.md) · [English](validation.en.md)

单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## 单测

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU / host | 31 个选定官方节点 | 部分验证 | [原始执行摘要](#execution-results) | 其他官方节点 |
| NVIDIA / CUDA | 51 个选定 L1 节点 | 部分验证 | [原始执行摘要](#execution-results) | 其他官方节点及当前默认固定版本 |
| AMD / ROCm | — | 未验证 | — | 尚无选定节点 |
| Ascend | — | 未验证 | — | 尚无选定节点 |

| 测试场景 | 选定节点数 | 设备记录 |
|---|---:|---|
| `tests/general/test_data_preprocess.py`<br>[Jittor data-preprocess7-candidate-v1-official](#execution-data-preprocess7-candidate-v1-official), [PyTorch data-preprocess7-native-v1-junit](#execution-data-preprocess7-native-v1-junit), [Jittor messages-host4-candidate-v1-official](#execution-messages-host4-candidate-v1-official), [PyTorch messages-host4-native-v1-junit](#execution-messages-host4-native-v1-junit), [Jittor provider-messages-host3-candidate-v1-official](#execution-provider-messages-host3-candidate-v1-official), [PyTorch provider-messages-host3-native-v1-junit](#execution-provider-messages-host3-native-v1-junit) | 14 | CPU / host |
| `tests/infer/test_infer_engine_limits.py`<br>[Jittor cpu-logic-candidate](#execution-cpu-logic-candidate), [PyTorch cpu-logic-oracle](#execution-cpu-logic-oracle) | 3 | CPU / host |
| `tests/infer/test_transformers_engine.py`<br>[Jittor transformers-engine-candidate](#execution-transformers-engine-candidate), [Jittor transformers-engine-candidate-v2](#execution-transformers-engine-candidate-v2), [Jittor transformers-engine-candidate-v3](#execution-transformers-engine-candidate-v3), [Jittor transformers-engine-candidate-v5](#execution-transformers-engine-candidate-v5), [PyTorch transformers-engine-oracle](#execution-transformers-engine-oracle), [PyTorch transformers-engine-oracle-placement-v2](#execution-transformers-engine-oracle-placement-v2) | 3 | NVIDIA / CUDA |
| `tests/megatron/test_ray_gkd.py`<br>[Jittor ray-gkd-candidate-cpu4](#execution-ray-gkd-candidate-cpu4), [Jittor ray-gkd-candidate-scheduler-cpu3](#execution-ray-gkd-candidate-scheduler-cpu3), [PyTorch ray-gkd-oracle-assemble-cpu](#execution-ray-gkd-oracle-assemble-cpu), [PyTorch ray-gkd-oracle-cpu5](#execution-ray-gkd-oracle-cpu5), [PyTorch ray-gkd-oracle-scheduler-cpu4](#execution-ray-gkd-oracle-scheduler-cpu4) | 7 | CPU / host |
| `tests/megatron/test_ray_gkd.py`<br>[Jittor ray-gkd-candidate-build-cuda](#execution-ray-gkd-candidate-build-cuda), [Jittor ray-gkd-candidate-cuda4](#execution-ray-gkd-candidate-cuda4), [Jittor ray-gkd-candidate-cuda4-l2](#execution-ray-gkd-candidate-cuda4-l2), [Jittor ray-gkd-candidate-cuda4-v2](#execution-ray-gkd-candidate-cuda4-v2), [PyTorch ray-gkd-oracle-build-cuda](#execution-ray-gkd-oracle-build-cuda), [PyTorch ray-gkd-oracle-cuda4](#execution-ray-gkd-oracle-cuda4), [PyTorch ray-gkd-oracle-cuda4-l2](#execution-ray-gkd-oracle-cuda4-l2) | 5 | NVIDIA / CUDA |
| `tests/test_align/test_rlhf_loss.py`<br>[Jittor rlhf-loss-candidate](#execution-rlhf-loss-candidate), [Jittor rlhf-loss-candidate-l2](#execution-rlhf-loss-candidate-l2), [PyTorch rlhf-loss-oracle](#execution-rlhf-loss-oracle), [PyTorch rlhf-loss-oracle-l2](#execution-rlhf-loss-oracle-l2), [PyTorch rlhf-loss-oracle-placement](#execution-rlhf-loss-oracle-placement) | 4 | NVIDIA / CUDA |
| `tests/train/test_pt.py`<br>`tests/train/test_rlsd_reweight.py`<br>`tests/train/test_sdar_loss.py`<br>`tests/train/test_sft.py`<br>`tests/train/test_vllm_importance_sampling_basic.py`<br>[Jittor full-sft-minimal-candidate-v1-official](#execution-full-sft-minimal-candidate-v1-official), [PyTorch full-sft-minimal-native-v1-junit](#execution-full-sft-minimal-native-v1-junit), [Jittor importance-candidate](#execution-importance-candidate), [PyTorch importance-oracle](#execution-importance-oracle), [Jittor lora-sft-minimal-candidate-v1-official](#execution-lora-sft-minimal-candidate-v1-official), [PyTorch lora-sft-minimal-native-v1-junit](#execution-lora-sft-minimal-native-v1-junit), [Jittor pretrain-minimal-candidate-v1-official](#execution-pretrain-minimal-candidate-v1-official), [Jittor pretrain-minimal-candidate-v2-official](#execution-pretrain-minimal-candidate-v2-official), [Jittor pretrain-minimal-candidate-v3-official](#execution-pretrain-minimal-candidate-v3-official), [PyTorch pretrain-minimal-native-junit](#execution-pretrain-minimal-native-junit), [PyTorch pretrain-minimal-native-v2-junit](#execution-pretrain-minimal-native-v2-junit), [PyTorch pretrain-minimal-native-v3-junit](#execution-pretrain-minimal-native-v3-junit), [Jittor rlsd-candidate](#execution-rlsd-candidate), [Jittor rlsd-candidate-l2](#execution-rlsd-candidate-l2), [PyTorch rlsd-oracle](#execution-rlsd-oracle), [PyTorch rlsd-oracle-l2](#execution-rlsd-oracle-l2), [Jittor sdar-candidate](#execution-sdar-candidate), [Jittor sdar-candidate-l2](#execution-sdar-candidate-l2), [Jittor sdar-candidate-l2-v2](#execution-sdar-candidate-l2-v2), [PyTorch sdar-oracle](#execution-sdar-oracle), [PyTorch sdar-oracle-l2](#execution-sdar-oracle-l2), [PyTorch sdar-oracle-l2-v2](#execution-sdar-oracle-l2-v2) | 34 | NVIDIA / CUDA |
| `tests/utils/test_assemble_teacher_topk_logprobs.py`<br>`tests/utils/test_max_reserved_memory.py`<br>[Jittor cpu-logic-candidate](#execution-cpu-logic-candidate), [PyTorch cpu-logic-oracle](#execution-cpu-logic-oracle), [Jittor ray-gkd-candidate-topk-cpu4](#execution-ray-gkd-candidate-topk-cpu4), [PyTorch ray-gkd-oracle-topk-cpu4](#execution-ray-gkd-oracle-topk-cpu4) | 7 | CPU / host |
| `tests/utils/test_multi_teacher.py`<br>`tests/utils/test_teacher_advantage.py`<br>[Jittor multi-teacher-candidate](#execution-multi-teacher-candidate), [Jittor multi-teacher-candidate-l2](#execution-multi-teacher-candidate-l2), [PyTorch multi-teacher-oracle](#execution-multi-teacher-oracle), [PyTorch multi-teacher-oracle-l2](#execution-multi-teacher-oracle-l2), [Jittor teacher-advantage-candidate](#execution-teacher-advantage-candidate), [PyTorch teacher-advantage-oracle](#execution-teacher-advantage-oracle), [PyTorch teacher-advantage-oracle-l2](#execution-teacher-advantage-oracle-l2) | 5 | NVIDIA / CUDA |

| 配置 / 设备 | 选择依据与复现命令 | 状态 / 限制 |
|---|---|---|
| 选定官方主机节点 / CPU | 各批原工具与 CLI 见[执行摘要](#execution-results)；未发布包装器及无法还原的原命令已标记。见[测试说明](testing.md)。 | 部分验证; 原始日志仓外留存 |
| 选定官方节点 / NVIDIA CUDA | 原工具、CLI 与独立参考见[执行摘要](#execution-results)；参见[测试说明](testing.md)。 | L1 51, L2 45, L3 0, L4 15; 等级有交集；整行仍未验收 |

参数化用例按去重后的实际收集节点计数；等级有交集，L4 为配套性能对照。历史限定结果不证明当前默认固定版本通过。

[上游源码索引](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests)（源码，非运行证据）· [执行摘要](#unit-execution-summaries) · [测试说明](testing.md)

<a id="unit-execution-summaries"></a>

### 执行摘要

<a id="unit-execution-general"></a>

#### 消息预处理

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/general/test_data_preprocess.py`。

选定 CPU/主机：14；CUDA L1/L2/L3/L4：0/0/0/0。原始 Jittor/原生批次：[Jittor data-preprocess7-candidate-v1-official](#execution-data-preprocess7-candidate-v1-official), [PyTorch data-preprocess7-native-v1-junit](#execution-data-preprocess7-native-v1-junit), [Jittor messages-host4-candidate-v1-official](#execution-messages-host4-candidate-v1-official), [PyTorch messages-host4-native-v1-junit](#execution-messages-host4-native-v1-junit), [Jittor provider-messages-host3-candidate-v1-official](#execution-provider-messages-host3-candidate-v1-official), [PyTorch provider-messages-host3-native-v1-junit](#execution-provider-messages-host3-native-v1-junit)。原始日志仓外留存；源码链接单独不构成执行证据。

<a id="unit-execution-infer"></a>

#### 推理与请求限制

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/infer/test_infer_engine_limits.py; tests/infer/test_transformers_engine.py`。

选定 CPU/主机：3；CUDA L1/L2/L3/L4：3/0/0/0。原始 Jittor/原生批次：[Jittor cpu-logic-candidate](#execution-cpu-logic-candidate), [PyTorch cpu-logic-oracle](#execution-cpu-logic-oracle); [Jittor transformers-engine-candidate](#execution-transformers-engine-candidate), [Jittor transformers-engine-candidate-v2](#execution-transformers-engine-candidate-v2), [Jittor transformers-engine-candidate-v3](#execution-transformers-engine-candidate-v3), [Jittor transformers-engine-candidate-v5](#execution-transformers-engine-candidate-v5), [PyTorch transformers-engine-oracle](#execution-transformers-engine-oracle), [PyTorch transformers-engine-oracle-placement-v2](#execution-transformers-engine-oracle-placement-v2)。原始日志仓外留存；源码链接单独不构成执行证据。

<a id="unit-execution-megatron"></a>

#### 教师输出与调度

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/megatron/test_ray_gkd.py`。

选定 CPU/主机：7；CUDA L1/L2/L3/L4：5/5/0/3。原始 Jittor/原生批次：[Jittor ray-gkd-candidate-cpu4](#execution-ray-gkd-candidate-cpu4), [Jittor ray-gkd-candidate-scheduler-cpu3](#execution-ray-gkd-candidate-scheduler-cpu3), [PyTorch ray-gkd-oracle-assemble-cpu](#execution-ray-gkd-oracle-assemble-cpu), [PyTorch ray-gkd-oracle-cpu5](#execution-ray-gkd-oracle-cpu5), [PyTorch ray-gkd-oracle-scheduler-cpu4](#execution-ray-gkd-oracle-scheduler-cpu4); [Jittor ray-gkd-candidate-build-cuda](#execution-ray-gkd-candidate-build-cuda), [Jittor ray-gkd-candidate-cuda4](#execution-ray-gkd-candidate-cuda4), [Jittor ray-gkd-candidate-cuda4-l2](#execution-ray-gkd-candidate-cuda4-l2), [Jittor ray-gkd-candidate-cuda4-v2](#execution-ray-gkd-candidate-cuda4-v2), [PyTorch ray-gkd-oracle-build-cuda](#execution-ray-gkd-oracle-build-cuda), [PyTorch ray-gkd-oracle-cuda4](#execution-ray-gkd-oracle-cuda4), [PyTorch ray-gkd-oracle-cuda4-l2](#execution-ray-gkd-oracle-cuda4-l2)。原始日志仓外留存；源码链接单独不构成执行证据。

<a id="unit-execution-align"></a>

#### 对齐损失

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/test_align/test_rlhf_loss.py`。

选定 CPU/主机：0；CUDA L1/L2/L3/L4：4/4/0/0。原始 Jittor/原生批次：[Jittor rlhf-loss-candidate](#execution-rlhf-loss-candidate), [Jittor rlhf-loss-candidate-l2](#execution-rlhf-loss-candidate-l2), [PyTorch rlhf-loss-oracle](#execution-rlhf-loss-oracle), [PyTorch rlhf-loss-oracle-l2](#execution-rlhf-loss-oracle-l2), [PyTorch rlhf-loss-oracle-placement](#execution-rlhf-loss-oracle-placement)。原始日志仓外留存；源码链接单独不构成执行证据。

<a id="unit-execution-train"></a>

#### 训练、损失与采样

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/train/test_pt.py; tests/train/test_rlsd_reweight.py; tests/train/test_sdar_loss.py; tests/train/test_sft.py; tests/train/test_vllm_importance_sampling_basic.py`。

选定 CPU/主机：0；CUDA L1/L2/L3/L4：34/31/0/7。原始 Jittor/原生批次：[Jittor full-sft-minimal-candidate-v1-official](#execution-full-sft-minimal-candidate-v1-official), [PyTorch full-sft-minimal-native-v1-junit](#execution-full-sft-minimal-native-v1-junit), [Jittor importance-candidate](#execution-importance-candidate), [PyTorch importance-oracle](#execution-importance-oracle), [Jittor lora-sft-minimal-candidate-v1-official](#execution-lora-sft-minimal-candidate-v1-official), [PyTorch lora-sft-minimal-native-v1-junit](#execution-lora-sft-minimal-native-v1-junit), [Jittor pretrain-minimal-candidate-v1-official](#execution-pretrain-minimal-candidate-v1-official), [Jittor pretrain-minimal-candidate-v2-official](#execution-pretrain-minimal-candidate-v2-official), [Jittor pretrain-minimal-candidate-v3-official](#execution-pretrain-minimal-candidate-v3-official), [PyTorch pretrain-minimal-native-junit](#execution-pretrain-minimal-native-junit), [PyTorch pretrain-minimal-native-v2-junit](#execution-pretrain-minimal-native-v2-junit), [PyTorch pretrain-minimal-native-v3-junit](#execution-pretrain-minimal-native-v3-junit), [Jittor rlsd-candidate](#execution-rlsd-candidate), [Jittor rlsd-candidate-l2](#execution-rlsd-candidate-l2), [PyTorch rlsd-oracle](#execution-rlsd-oracle), [PyTorch rlsd-oracle-l2](#execution-rlsd-oracle-l2), [Jittor sdar-candidate](#execution-sdar-candidate), [Jittor sdar-candidate-l2](#execution-sdar-candidate-l2), [Jittor sdar-candidate-l2-v2](#execution-sdar-candidate-l2-v2), [PyTorch sdar-oracle](#execution-sdar-oracle), [PyTorch sdar-oracle-l2](#execution-sdar-oracle-l2), [PyTorch sdar-oracle-l2-v2](#execution-sdar-oracle-l2-v2)。原始日志仓外留存；源码链接单独不构成执行证据。

<a id="unit-execution-utils"></a>

#### 工具计算

上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：`tests/utils/test_assemble_teacher_topk_logprobs.py; tests/utils/test_max_reserved_memory.py; tests/utils/test_multi_teacher.py; tests/utils/test_teacher_advantage.py`。

选定 CPU/主机：7；CUDA L1/L2/L3/L4：5/5/0/5。原始 Jittor/原生批次：[Jittor cpu-logic-candidate](#execution-cpu-logic-candidate), [PyTorch cpu-logic-oracle](#execution-cpu-logic-oracle), [Jittor ray-gkd-candidate-topk-cpu4](#execution-ray-gkd-candidate-topk-cpu4), [PyTorch ray-gkd-oracle-topk-cpu4](#execution-ray-gkd-oracle-topk-cpu4); [Jittor multi-teacher-candidate](#execution-multi-teacher-candidate), [Jittor multi-teacher-candidate-l2](#execution-multi-teacher-candidate-l2), [PyTorch multi-teacher-oracle](#execution-multi-teacher-oracle), [PyTorch multi-teacher-oracle-l2](#execution-multi-teacher-oracle-l2), [Jittor teacher-advantage-candidate](#execution-teacher-advantage-candidate), [PyTorch teacher-advantage-oracle](#execution-teacher-advantage-oracle), [PyTorch teacher-advantage-oracle-l2](#execution-teacher-advantage-oracle-l2)。原始日志仓外留存；源码链接单独不构成执行证据。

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

<a id="execution-results"></a>

## 执行结果

以下为原始官方 pytest 回执的已核对白名单公开摘录。重跑批次和独立参考不累加到选定节点覆盖数。私有原始日志、机器路径及内部回执哈希不公开。`$CANDIDATE_PY`、`$ORACLE_PY` 分别表示实跑候选/参考解释器，`$EVIDENCE` 表示原输出根，`$LOCAL_WRAPPER` 表示未发布的任务局部包装器。下方命令替换路径根并省略 shell 标准输出重定向，原 CLI 参数不变；需在固定 Swift 源码及对应隔离环境中执行。仓内[运行器](../tools/run_upstream_tests.py)和[测试说明](testing.md)说明公开入口。

[公开脱敏批次索引](../support/public-unit-executions.json)

<a id="execution-cpu-logic-candidate"></a>

### Jittor · cpu-logic-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 6 | 6 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_missing_memory_api_returns_zero`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_model_parallel_reports_per_device_maximum`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_non_model_parallel_uses_current_device`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_caps_requested_tokens_to_available_context`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_rejects_prompt_longer_than_context`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_rejects_prompt_that_leaves_no_generation_space`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/utils/test_max_reserved_memory.py' --node 'tests/infer/test_infer_engine_limits.py' --output "$EVIDENCE/cpu-logic/candidate.json"
```

原任务启动脚本：`run_candidate_cpu_logic.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-cpu-logic-oracle"></a>

### 独立 PyTorch · cpu-logic-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 6 | 6 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_missing_memory_api_returns_zero`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_model_parallel_reports_per_device_maximum`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_non_model_parallel_uses_current_device`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_caps_requested_tokens_to_available_context`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_rejects_prompt_longer_than_context`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_rejects_prompt_that_leaves_no_generation_space`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/utils/test_max_reserved_memory.py' --node 'tests/infer/test_infer_engine_limits.py' --output "$EVIDENCE/cpu-logic/oracle.json"
```

原任务启动脚本：`run_oracle_cpu_logic.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-data-preprocess7-candidate-v1-official"></a>

### Jittor · data-preprocess7-candidate-v1-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 7 | 7 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_pretrain_candidate_resolver.py" --backend jittor --device cpu --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset' --output "$EVIDENCE/official.json"
```

原任务启动脚本：`run_candidate_data_preprocess7.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

仓内复现入口（不同于未发布的包装器；不复现其 resolver/observer 行为）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset' --output "$EVIDENCE/official.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-data-preprocess7-native-v1-junit"></a>

### 独立 PyTorch · data-preprocess7-native-v1-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU | 7 | 7 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s -p pretrain_native_observer "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_oracle_data_preprocess7.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-full-sft-minimal-candidate-v1-official"></a>

### Jittor · full-sft-minimal-candidate-v1-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_sft.py::test_full_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_pretrain_candidate_resolver.py" --backend jittor --device cuda --node 'tests/train/test_sft.py::test_full_sft_minimal' --output "$EVIDENCE/official.json"
```

原任务启动脚本：`run_candidate_full_sft_minimal.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

仓内复现入口（不同于未发布的包装器；不复现其 resolver/observer 行为）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sft.py::test_full_sft_minimal' --output "$EVIDENCE/official.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-full-sft-minimal-native-v1-junit"></a>

### 独立 PyTorch · full-sft-minimal-native-v1-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sft.py::test_full_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s -p pretrain_native_observer "$UPSTREAM/tests/train/test_sft.py::test_full_sft_minimal" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_oracle_full_sft_minimal.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-importance-candidate"></a>

### Jittor · importance-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 16 | 16 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_token_truncate_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_token_mask_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_sequence_truncate_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_sequence_mask_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_threshold_sensitivity`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_completion_mask`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_edge_cases`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_safety_bound`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_ess_uniform_weights`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_ess_varied_weights`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_token_truncate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_token_mask`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_sequence_level`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_kl_divergence_same_policy`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_k3_kl_estimator`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_chi2_divergence`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_vllm_importance_sampling_basic.py' --output "$EVIDENCE/importance/candidate.json"
```

原任务启动脚本：`run_candidate_importance.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-importance-oracle"></a>

### 独立 PyTorch · importance-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 16 | 16 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_token_truncate_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_token_mask_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_sequence_truncate_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_sequence_mask_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_threshold_sensitivity`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_completion_mask`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_edge_cases`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_safety_bound`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_ess_uniform_weights`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_ess_varied_weights`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_token_truncate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_token_mask`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_sequence_level`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_kl_divergence_same_policy`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_k3_kl_estimator`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_chi2_divergence`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_vllm_importance_sampling_basic.py' --output "$EVIDENCE/importance/oracle.json"
```

原任务启动脚本：`run_oracle_importance.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-lora-sft-minimal-candidate-v1-official"></a>

### Jittor · lora-sft-minimal-candidate-v1-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_sft.py::test_lora_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_pretrain_candidate_resolver.py" --backend jittor --device cuda --node 'tests/train/test_sft.py::test_lora_sft_minimal' --output "$EVIDENCE/official.json"
```

原任务启动脚本：`run_candidate_lora_sft_minimal.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

仓内复现入口（不同于未发布的包装器；不复现其 resolver/observer 行为）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sft.py::test_lora_sft_minimal' --output "$EVIDENCE/official.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-lora-sft-minimal-native-v1-junit"></a>

### 独立 PyTorch · lora-sft-minimal-native-v1-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sft.py::test_lora_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s -p pretrain_native_observer "$UPSTREAM/tests/train/test_sft.py::test_lora_sft_minimal" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_oracle_lora_sft_minimal.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-messages-host4-candidate-v1-official"></a>

### Jittor · messages-host4-candidate-v1-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_empty_rejected_messages_does_not_crash`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_valid_rejected_messages_preserved`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_parallel_tool_calls`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_is_auto_detected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_empty_rejected_messages_does_not_crash' --node 'tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_valid_rejected_messages_preserved' --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_parallel_tool_calls' --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_is_auto_detected' --output "$EVIDENCE/official.json"
```

原任务启动脚本：`run_candidate_messages_host4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-messages-host4-native-v1-junit"></a>

### 独立 PyTorch · messages-host4-native-v1-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_empty_rejected_messages_does_not_crash`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_valid_rejected_messages_preserved`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_parallel_tool_calls`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_is_auto_detected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s "$UPSTREAM/tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_empty_rejected_messages_does_not_crash" "$UPSTREAM/tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_valid_rejected_messages_preserved" "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_parallel_tool_calls" "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_is_auto_detected" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_oracle_messages_host4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-multi-teacher-candidate"></a>

### Jittor · multi-teacher-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_no_teacher`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_scalar_coef`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_zero_coef_no_injection`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef' --output "$EVIDENCE/multi-teacher/candidate.json"
```

原任务启动脚本：`run_candidate_multi_teacher.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-multi-teacher-candidate-l2"></a>

### Jittor · multi-teacher-candidate-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_no_teacher`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_scalar_coef`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_zero_coef_no_injection`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef' --output "$EVIDENCE/multi-teacher/candidate-l2.json"
```

原任务启动脚本：`run_candidate_multi_teacher_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-multi-teacher-oracle"></a>

### 独立 PyTorch · multi-teacher-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_no_teacher`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_scalar_coef`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_zero_coef_no_injection`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef' --output "$EVIDENCE/multi-teacher/oracle.json"
```

原任务启动脚本：`run_oracle_multi_teacher.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-multi-teacher-oracle-l2"></a>

### 独立 PyTorch · multi-teacher-oracle-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_no_teacher`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_scalar_coef`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_zero_coef_no_injection`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef' --output "$EVIDENCE/multi-teacher/oracle-l2.json"
```

原任务启动脚本：`run_oracle_multi_teacher_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-pretrain-minimal-candidate-v1-official"></a>

### Jittor · pretrain-minimal-candidate-v1-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 0 | 1 | 0 | 0 | 1 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

失败边界：兼容层缺少真实 SummaryWriter，实现前原始训练节点失败。

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

现存运行器无法独立还原当时实跑命令。

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：现存运行器不能独立还原历史原命令；此处仅列仓内复现入口.

公开复现入口；原命令未能还原，等价性待核：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_pt.py::test_pretrain_minimal' --output "$EVIDENCE/official.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-pretrain-minimal-candidate-v2-official"></a>

### Jittor · pretrain-minimal-candidate-v2-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

现存运行器无法独立还原当时实跑命令。

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：现存运行器不能独立还原历史原命令；此处仅列仓内复现入口.

公开复现入口；原命令未能还原，等价性待核：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_pt.py::test_pretrain_minimal' --output "$EVIDENCE/official.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-pretrain-minimal-candidate-v3-official"></a>

### Jittor · pretrain-minimal-candidate-v3-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_pretrain_candidate_resolver.py" --backend jittor --device cuda --node 'tests/train/test_pt.py::test_pretrain_minimal' --output "$EVIDENCE/official.json"
```

原任务启动脚本：`run_candidate_pretrain_minimal.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

仓内复现入口（不同于未发布的包装器；不复现其 resolver/observer 行为）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_pt.py::test_pretrain_minimal' --output "$EVIDENCE/official.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-pretrain-minimal-native-junit"></a>

### 独立 PyTorch · pretrain-minimal-native-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 0 | 1 | 0 | 0 | 未核实 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

失败边界：原始原生节点在 ModelScope 模型解析时失败。

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

现存运行器无法独立还原当时实跑命令。

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：现存运行器不能独立还原历史原命令及进程退出码；JUnit/控制台原件仍仓外保留.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-pretrain-minimal-native-v2-junit"></a>

### 独立 PyTorch · pretrain-minimal-native-v2-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 0 | 1 | 0 | 0 | 未核实 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

失败边界：原始原生节点因 Value.__init__ 缺少 dtype 参数失败。

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

现存运行器无法独立还原当时实跑命令。

原任务启动脚本：未能还原。任务局部启动脚本未纳入本公开仓库。

命令来源：现存运行器不能独立还原历史原命令及进程退出码；JUnit/控制台原件仍仓外保留.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-pretrain-minimal-native-v3-junit"></a>

### 独立 PyTorch · pretrain-minimal-native-v3-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s -p pretrain_native_observer "$UPSTREAM/tests/train/test_pt.py::test_pretrain_minimal" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_oracle_pretrain_minimal.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-provider-messages-host3-candidate-v1-official"></a>

### Jittor · provider-messages-host3-candidate-v1-official

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_multimodal_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_multimodal_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_multimodal_content_blocks' --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_content_blocks' --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_multimodal_content_blocks' --output "$EVIDENCE/official.json"
```

原任务启动脚本：`run_candidate_provider_messages_host3.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-provider-messages-host3-native-v1-junit"></a>

### 独立 PyTorch · provider-messages-host3-native-v1-junit

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 版本未记录; native PyTorch 版本未记录; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_multimodal_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_multimodal_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" -m pytest -q -s "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_multimodal_content_blocks" "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_content_blocks" "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_multimodal_content_blocks" --junitxml="$EVIDENCE/junit.xml"
```

原任务启动脚本：`run_oracle_provider_messages_host3.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-build-cuda"></a>

### Jittor · ray-gkd-candidate-build-cuda

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length' --output "$EVIDENCE/ray-gkd/candidate-build-cuda.json"
```

原任务启动脚本：`run_candidate_ray_gkd_build_cuda.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-cpu4"></a>

### Jittor · ray-gkd-candidate-cpu4

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_offbyone_single_token`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_drops_empty_placeholder`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_non_padding_free_stacks_on_batch_dim`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_opsd_keeps_teacher_length_not_student_target`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_offbyone_single_token' --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_drops_empty_placeholder' --node 'tests/megatron/test_ray_gkd.py::test_collate_non_padding_free_stacks_on_batch_dim' --node 'tests/megatron/test_ray_gkd.py::test_collate_opsd_keeps_teacher_length_not_student_target' --output "$EVIDENCE/ray-gkd/candidate-cpu4.json"
```

原任务启动脚本：`run_candidate_ray_gkd_cpu4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-cuda4"></a>

### Jittor · ray-gkd-candidate-cuda4

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 0 | 0 | 0 | 0 | 0 | 1 | 未检测 |

实测软件：Swift 版本未记录; Jittor/compat None / None, torch API None; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

失败边界：运行器在收集官方节点前退出；此回执不证明官方测试通过。

未收集到官方节点；原收集失败保留。

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/candidate-cuda4.json"
```

原任务启动脚本：`run_candidate_ray_gkd_cuda4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-cuda4-l2"></a>

### Jittor · ray-gkd-candidate-cuda4-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/candidate-cuda4-l2.json"
```

原任务启动脚本：`run_candidate_ray_gkd_cuda4_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-cuda4-v2"></a>

### Jittor · ray-gkd-candidate-cuda4-v2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/candidate-cuda4-v2.json"
```

原任务启动脚本：`run_candidate_ray_gkd_cuda4_v2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-scheduler-cpu3"></a>

### Jittor · ray-gkd-candidate-scheduler-cpu3

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_initializes_scheduler`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_none_when_not_configured`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_unknown_scheduler_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_initializes_scheduler' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_none_when_not_configured' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_unknown_scheduler_raises' --output "$EVIDENCE/ray-gkd/candidate-scheduler-cpu3.json"
```

原任务启动脚本：`run_candidate_ray_gkd_scheduler_cpu3.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-candidate-topk-cpu4"></a>

### Jittor · ray-gkd-candidate-topk-cpu4

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets' --output "$EVIDENCE/ray-gkd/candidate-topk-cpu4.json"
```

原任务启动脚本：`run_candidate_teacher_topk_cpu4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-assemble-cpu"></a>

### 独立 PyTorch · ray-gkd-oracle-assemble-cpu

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_megatron_assemble_teacher_outputs_api_topk_rolls_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/megatron/test_ray_gkd.py::test_megatron_assemble_teacher_outputs_api_topk_rolls_labels' --output "$EVIDENCE/ray-gkd/oracle-assemble-cpu.json"
```

原任务启动脚本：`run_oracle_ray_gkd_assemble_cpu.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-build-cuda"></a>

### 独立 PyTorch · ray-gkd-oracle-build-cuda

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length' --output "$EVIDENCE/ray-gkd/oracle-build-cuda.json"
```

原任务启动脚本：`run_oracle_ray_gkd_build_cuda.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-cpu5"></a>

### 独立 PyTorch · ray-gkd-oracle-cpu5

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 5 | 4 | 1 | 0 | 0 | 1 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

失败边界：一个原始无 padding 拼接断言失败，其余四节点通过。

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_concat_and_offbyone_pad`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_offbyone_single_token`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_drops_empty_placeholder`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_non_padding_free_stacks_on_batch_dim`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_opsd_keeps_teacher_length_not_student_target`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_concat_and_offbyone_pad' --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_offbyone_single_token' --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_drops_empty_placeholder' --node 'tests/megatron/test_ray_gkd.py::test_collate_non_padding_free_stacks_on_batch_dim' --node 'tests/megatron/test_ray_gkd.py::test_collate_opsd_keeps_teacher_length_not_student_target' --output "$EVIDENCE/ray-gkd/oracle-cpu5.json"
```

原任务启动脚本：`run_oracle_ray_gkd_cpu5.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-cuda4"></a>

### 独立 PyTorch · ray-gkd-oracle-cuda4

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/oracle-cuda4.json"
```

原任务启动脚本：`run_oracle_ray_gkd_cuda4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-cuda4-l2"></a>

### 独立 PyTorch · ray-gkd-oracle-cuda4-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/oracle-cuda4-l2.json"
```

原任务启动脚本：`run_oracle_ray_gkd_cuda4_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-scheduler-cpu4"></a>

### 独立 PyTorch · ray-gkd-oracle-scheduler-cpu4

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 3 | 1 | 0 | 0 | 1 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

失败边界：一个原始调度节点未能从记录的 Swift protocol 导入 Message。

实际收集的完整官方 nodeid：

- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_initializes_scheduler`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_none_when_not_configured`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_unknown_scheduler_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_generate_uses_multi_turn_scheduler`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_initializes_scheduler' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_none_when_not_configured' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_unknown_scheduler_raises' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_generate_uses_multi_turn_scheduler' --output "$EVIDENCE/ray-gkd/oracle-scheduler-cpu4.json"
```

原任务启动脚本：`run_oracle_ray_gkd_scheduler_cpu4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-ray-gkd-oracle-topk-cpu4"></a>

### 独立 PyTorch · ray-gkd-oracle-topk-cpu4

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets' --output "$EVIDENCE/ray-gkd/oracle-topk-cpu4.json"
```

原任务启动脚本：`run_oracle_teacher_topk_cpu4.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlhf-loss-candidate"></a>

### Jittor · rlhf-loss-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax' --output "$EVIDENCE/rlhf-loss/candidate.json"
```

原任务启动脚本：`run_candidate_rlhf_loss.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlhf-loss-candidate-l2"></a>

### Jittor · rlhf-loss-candidate-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax' --output "$EVIDENCE/rlhf-loss/candidate-l2.json"
```

原任务启动脚本：`run_candidate_rlhf_loss_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlhf-loss-oracle"></a>

### 独立 PyTorch · rlhf-loss-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax' --output "$EVIDENCE/rlhf-loss/oracle.json"
```

原任务启动脚本：`run_oracle_rlhf_loss.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlhf-loss-oracle-l2"></a>

### 独立 PyTorch · rlhf-loss-oracle-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax' --output "$EVIDENCE/rlhf-loss/oracle-l2.json"
```

原任务启动脚本：`run_oracle_rlhf_loss_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlhf-loss-oracle-placement"></a>

### 独立 PyTorch · rlhf-loss-oracle-placement

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]' --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]' --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]' --output "$EVIDENCE/rlhf-loss/oracle-placement.json"
```

原任务启动脚本：`run_oracle_rlhf_loss_placement.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlsd-candidate"></a>

### Jittor · rlsd-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 7 | 7 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_rlsd_reweight.py::test_matches_reference_full_rlsd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_matches_reference_mixed_lambda`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_lambda_zero_is_plain_broadcast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_clip_bounds_respected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_sign_flip_for_negative_advantage`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_negative_only_leaves_positive_sequences_untouched`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_no_grad_flows_through_reweight`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_rlsd_reweight.py' --output "$EVIDENCE/rlsd/candidate.json"
```

原任务启动脚本：`run_candidate_rlsd.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlsd-candidate-l2"></a>

### Jittor · rlsd-candidate-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 7 | 7 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_rlsd_reweight.py::test_matches_reference_full_rlsd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_matches_reference_mixed_lambda`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_lambda_zero_is_plain_broadcast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_clip_bounds_respected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_sign_flip_for_negative_advantage`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_negative_only_leaves_positive_sequences_untouched`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_no_grad_flows_through_reweight`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_rlsd_reweight.py' --output "$EVIDENCE/rlsd/candidate-l2.json"
```

原任务启动脚本：`run_candidate_rlsd_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlsd-oracle"></a>

### 独立 PyTorch · rlsd-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 7 | 7 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_rlsd_reweight.py::test_matches_reference_full_rlsd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_matches_reference_mixed_lambda`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_lambda_zero_is_plain_broadcast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_clip_bounds_respected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_sign_flip_for_negative_advantage`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_negative_only_leaves_positive_sequences_untouched`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_no_grad_flows_through_reweight`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_rlsd_reweight.py' --output "$EVIDENCE/rlsd/oracle.json"
```

原任务启动脚本：`run_oracle_rlsd.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-rlsd-oracle-l2"></a>

### 独立 PyTorch · rlsd-oracle-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 7 | 7 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_rlsd_reweight.py::test_matches_reference_full_rlsd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_matches_reference_mixed_lambda`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_lambda_zero_is_plain_broadcast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_clip_bounds_respected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_sign_flip_for_negative_advantage`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_negative_only_leaves_positive_sequences_untouched`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_no_grad_flows_through_reweight`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_rlsd_reweight.py' --output "$EVIDENCE/rlsd/oracle-l2.json"
```

原任务启动脚本：`run_oracle_rlsd_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-sdar-candidate"></a>

### Jittor · sdar-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/candidate.json"
```

原任务启动脚本：`run_candidate_sdar.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-sdar-candidate-l2"></a>

### Jittor · sdar-candidate-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 8 | 1 | 0 | 0 | 1 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

失败边界：原始 student 梯度断言失败：student_lp.grad 为 None；后续修正运行另行保留。

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/candidate-l2.json"
```

原任务启动脚本：`run_candidate_sdar_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-sdar-candidate-l2-v2"></a>

### Jittor · sdar-candidate-l2-v2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/candidate-l2-v2.json"
```

原任务启动脚本：`run_candidate_sdar_l2_v2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-sdar-oracle"></a>

### 独立 PyTorch · sdar-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/oracle.json"
```

原任务启动脚本：`run_oracle_sdar.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-sdar-oracle-l2"></a>

### 独立 PyTorch · sdar-oracle-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/oracle-l2.json"
```

原任务启动脚本：`run_oracle_sdar_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-sdar-oracle-l2-v2"></a>

### 独立 PyTorch · sdar-oracle-l2-v2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/oracle-l2-v2.json"
```

原任务启动脚本：`run_oracle_sdar_l2_v2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-teacher-advantage-candidate"></a>

### Jittor · teacher-advantage-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 2 | 2 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_helpers_ignore_nonfinite_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)
- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_kl_masks_padding_before_exp`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/utils/test_teacher_advantage.py' --output "$EVIDENCE/teacher-advantage/candidate.json"
```

原任务启动脚本：`run_candidate_teacher_advantage.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-teacher-advantage-oracle"></a>

### 独立 PyTorch · teacher-advantage-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 2 | 2 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_helpers_ignore_nonfinite_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)
- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_kl_masks_padding_before_exp`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/utils/test_teacher_advantage.py' --output "$EVIDENCE/teacher-advantage/oracle.json"
```

原任务启动脚本：`run_oracle_teacher_advantage.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-teacher-advantage-oracle-l2"></a>

### 独立 PyTorch · teacher-advantage-oracle-l2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 2 | 2 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_helpers_ignore_nonfinite_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)
- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_kl_masks_padding_before_exp`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/utils/test_teacher_advantage.py' --output "$EVIDENCE/teacher-advantage/oracle-l2.json"
```

原任务启动脚本：`run_oracle_teacher_advantage_l2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-transformers-engine-candidate"></a>

### Jittor · transformers-engine-candidate

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 0 | 0 | 0 | 0 | 1 | 2 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

失败边界：解析 Qwen 模型时收集失败，未执行原始节点。

未收集到官方节点；原收集失败保留。

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate.json"
```

原任务启动脚本：`run_candidate_transformers_engine.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-transformers-engine-candidate-v2"></a>

### Jittor · transformers-engine-candidate-v2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 0 | 0 | 0 | 0 | 1 | 2 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

失败边界：解析 Qwen 模型时收集失败，未执行原始节点。

未收集到官方节点；原收集失败保留。

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate-v2.json"
```

原任务启动脚本：`run_candidate_transformers_engine_v2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-transformers-engine-candidate-v3"></a>

### Jittor · transformers-engine-candidate-v3

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 0 | 0 | 0 | 0 | 1 | 2 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

失败边界：解析 Qwen 模型时收集失败，未执行原始节点。

未收集到官方节点；原收集失败保留。

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate-v3.json"
```

原任务启动脚本：`run_candidate_transformers_engine_v3.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-transformers-engine-candidate-v5"></a>

### Jittor · transformers-engine-candidate-v5

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。

实测软件：Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

实际收集的完整官方 nodeid：

- [`tests/infer/test_transformers_engine.py::test_batch_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_stream_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_single_infer_with_system`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_qwen_child_observer.py" --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate-v5.json"
```

原任务启动脚本：`run_candidate_transformers_engine_v5.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向.

仓内复现入口（不同于未发布的包装器；不复现其 resolver/observer 行为）：

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate-v5.json"
```

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-transformers-engine-oracle"></a>

### 独立 PyTorch · transformers-engine-oracle

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/infer/test_transformers_engine.py::test_batch_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_stream_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_single_infer_with_system`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/oracle.json"
```

原任务启动脚本：`run_oracle_transformers_engine.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-transformers-engine-oracle-placement-v2"></a>

### 独立 PyTorch · transformers-engine-oracle-placement-v2

| 设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 未检测 |

实测软件：Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

实际收集的完整官方 nodeid：

- [`tests/infer/test_transformers_engine.py::test_batch_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_stream_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_single_infer_with_system`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)

实跑 CLI（路径根改用变量；省略标准输出重定向）：

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/oracle-placement-v2.json"
```

原任务启动脚本：`run_oracle_transformers_engine_placement_v2.sh`。任务局部启动脚本未纳入本公开仓库。

命令来源：已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向.

等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。

<a id="execution-performance-companions"></a>

### 配套性能测量（非官方 pytest）

下列任务局部 benchmark 脚本分别由候选与独立原生解释器执行；它们不是仓内官方测试运行器，本次也未作为可复现工具发布。

| 对应测试文件 | 任务局部工具 | 测量场景 | 候选/原生延迟比 | 峰值分配比 | 结果 / 边界 |
|---|---|---|---:|---:|---|
| `tests/utils/test_teacher_advantage.py` | `bench_teacher_advantage_l4.py` | mask_before_exp_large_finite_padding | 1.009 | 0.520 | 通过; 两个选定 CUDA 辅助场景；峰值等于实测存活基线 |
| `tests/utils/test_teacher_advantage.py` | `bench_teacher_advantage_l4.py` | ignore_nonfinite_padding | 0.890 | 0.618 | 通过; 两个选定 CUDA 辅助场景；峰值等于实测存活基线 |
| `tests/utils/test_multi_teacher.py` | `bench_multi_teacher_l4.py` | scalar_coef | 1.133 | 0.625 | 通过; 三个选定 CUDA 辅助场景 |
| `tests/utils/test_multi_teacher.py` | `bench_multi_teacher_l4.py` | no_teacher | 2.353 | 1.000 | 通过; 三个选定 CUDA 辅助场景 |
| `tests/utils/test_multi_teacher.py` | `bench_multi_teacher_l4.py` | zero_coef | 2.345 | 1.000 | 通过; 三个选定 CUDA 辅助场景 |
| `tests/train/test_rlsd_reweight.py` | `bench_rlsd_l4_v2.py` | full | 2.873 | 0.455 | 通过; 仅四个前向分支；反向性能尚未覆盖 |
| `tests/train/test_rlsd_reweight.py` | `bench_rlsd_l4_v2.py` | mixed | 2.944 | 0.455 | 通过; 仅四个前向分支；反向性能尚未覆盖 |
| `tests/train/test_rlsd_reweight.py` | `bench_rlsd_l4_v2.py` | zero_lambda | 2.935 | 0.455 | 通过; 仅四个前向分支；反向性能尚未覆盖 |
| `tests/train/test_rlsd_reweight.py` | `bench_rlsd_l4_v2.py` | negative_only | 2.180 | 0.455 | 通过; 仅四个前向分支；反向性能尚未覆盖 |
| `tests/megatron/test_ray_gkd.py` | `bench_ray_extract_active_l4_v2.py` | bounded extract-active companion | 2.034 | 0.835 | 通过; 仅限定教师输出提取；完整任务未覆盖 |

这些测量与选定官方节点配套，不增加官方 pytest 通过数，也不表示整行 L4 通过。

