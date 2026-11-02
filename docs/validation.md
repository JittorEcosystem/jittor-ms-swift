# 验证记录

[中文](validation.md) · [English](validation.en.md)

与支持表由同一份范围和证据生成，每项任务有固定章节。执行记录不自动等于数值验收。

[支持范围](support.md) · [测试说明](testing.md)

## 单测与当前验收

已记录 Jittor 官方测试运行：0 份；完整通过的节点/硬件组合：0 个。这是执行记录，不自动等于数值验收；原生 PyTorch 烟测和历史运行不计入当前 Jittor 运行。

[测试范围与复现命令](testing.md) · `python tools/run_host_tests.py`

已记录主机契约：51 通过、0 跳过；不代表数值或设备验收。

本次 host 验证选择：`tests/test_contracts.py`, `tests/test_acceptance_text.py`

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

**代表配置验收**：每项任务在运行前选择当前硬件可执行的代表脚本、模型/checkpoint、dtype、device、容差及目标验收等级，并与相同配置的独立原生 PyTorch 参考比较。指标任务可不涉及模型/checkpoint，但须声明具体指标、输入和状态。无需跑通整个目录的所有脚本或模型；未选择或缺少硬件的配置保持未验证，不记为失败，也不阻塞已选代表配置的验收。通过结论仅覆盖记录的配置，不外推其他模型。“部分”表示任务覆盖范围有限，不表示代表配置验收失败。

表格将单测汇总为一行，与可执行的官方脚本/CLI 入口并列。所需资源与依赖以固定来源为准；模块行不表示所有参数化节点均通过。



<a id="unit-tests"></a>

## 单测

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-megatron-export-py"></a>

## Megatron 模型导出

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/export.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-megatron-pt-py"></a>

## Megatron 预训练

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/pt.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-megatron-rlhf-py"></a>

## Megatron 偏好与强化学习训练

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/rlhf.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-megatron-sft-py"></a>

## Megatron 监督微调

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/sft.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-app-py"></a>

## 应用交互

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/app.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-deploy-py"></a>

## 模型部署

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/deploy.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-eval-py"></a>

## 模型评估

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/eval.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-export-py"></a>

## 模型导出

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/export.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-infer-py"></a>

## 模型推理

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/infer.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-merge-lora-py"></a>

## LoRA 合并

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/merge_lora.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-pt-py"></a>

## 预训练

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/pt.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-rlhf-py"></a>

## 偏好与强化学习训练

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rlhf.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-rollout-py"></a>

## 采样服务

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rollout.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-sample-py"></a>

## 样本生成

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sample.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-sft-py"></a>

## 监督微调

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sft.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="swift-cli-web-ui-py"></a>

## 网页交互界面

[官方任务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/web_ui.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| CUDA | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ROCM | 尚未登记配置 | 未验证 | — | 全部配置未验证 |
| ASCEND | 尚未登记配置 | 未验证 | — | 全部配置未验证 |

<a id="execution-results"></a>

## 执行摘要

尚未登记官方候选端执行。Host/源码检查不代表模型或硬件验收。

