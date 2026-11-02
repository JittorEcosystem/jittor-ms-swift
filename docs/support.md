# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

主机契约：50 通过、0 跳过；没有张量/设备执行。主仓历史运行不算本仓当前验收。

已记录 Jittor 官方测试运行：0 份；完整通过的节点/硬件组合：0 个。这是执行记录，不自动等于数值验收；原生 PyTorch 烟测和历史运行不计入当前 Jittor 运行。

[测试范围与复现命令](testing.md) · `python tools/run_host_tests.py`

### 集成工具契约

以下保留已有本仓检查，不代表上游功能全集。fixture 通过不能提升完整工作流的支持状态。

| 能力 | 主机证据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|---|
| 包、版本、来源与证据工具负向检查 | tool_contracts_only | 待验收 | 待验收 | 待验收 | 待验收 |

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

## 官方能力范围

固定上游：[ms-swift 4.5.2 @ ff5128777dd3](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/README.md)。

按固定源码展开 9 类、343 个能力条目。模型家族、训练注册与可选教程分开列出，存在交叉；条目数不是支持率，也不表示任意组合均可运行。

每行链接到固定版本的官方实现、配置、示例或指南。可选指南和 prototype 模块保留其可选/原型性质。“待验收”表示尚无 Jittor 验收证据，不表示上游没有该能力。

这是从官方入口发现的验收清单，不是所有行为的完整规格。具体模型 checkpoint、dtype、训练配方、worker 进程和硬件组合仍需分别验收。配置、源码模块和测试文件的完整发现目录见[上游指南](upstream-guide.md)。

### 官方 CLI 与工作流入口

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [app：官方 CLI 与工作流入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deploy：官方 CLI 与工作流入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [eval：官方 CLI 与工作流入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [export：官方 CLI 与工作流入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [infer：官方 CLI 与工作流入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [merge-lora：官方 CLI 与工作流入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pt：官方 CLI 与工作流入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rlhf：官方 CLI 与工作流入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rollout：官方 CLI 与工作流入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sample：官方 CLI 与工作流入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sft：官方 CLI 与工作流入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [web-ui：官方 CLI 与工作流入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### 训练任务类型

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [causal_lm：训练任务类型](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/base_args/model_args.py) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/megatron_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [embedding：训练任务类型](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/base_args/model_args.py) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/megatron_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [generative_reranker：训练任务类型](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/base_args/model_args.py) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/megatron_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [reranker：训练任务类型](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/base_args/model_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [seq_cls：训练任务类型](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/base_args/model_args.py) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/megatron_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### 标准 Trainer

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [causal_lm：标准 Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/trainers/trainer_factory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cpo：标准 Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/trainers/trainer_factory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dpo：标准 Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/trainers/trainer_factory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [embedding：标准 Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/trainers/trainer_factory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [generative_reranker：标准 Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/trainers/trainer_factory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gkd：标准 Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/trainers/trainer_factory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [grpo：标准 Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/trainers/trainer_factory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kto：标准 Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/trainers/trainer_factory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [orpo：标准 Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/trainers/trainer_factory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ppo：标准 Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/trainers/trainer_factory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [reranker：标准 Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/trainers/trainer_factory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rm：标准 Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/trainers/trainer_factory.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [seq_cls：标准 Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/trainers/trainer_factory.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### RLHF 方法

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [cpo：RLHF 方法](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/rlhf_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dpo：RLHF 方法](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/rlhf_args.py) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/megatron_args.py) / [3](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/rlhf_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gkd：RLHF 方法](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/rlhf_args.py) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/megatron_args.py) / [3](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/rlhf_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [grpo：RLHF 方法](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/rlhf_args.py) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/megatron_args.py) / [3](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/rlhf_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kto：RLHF 方法](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/rlhf_args.py) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/megatron_args.py) / [3](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/rlhf_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [orpo：RLHF 方法](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/rlhf_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ppo：RLHF 方法](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/rlhf_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rm：RLHF 方法](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/rlhf_args.py) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/megatron_args.py) / [3](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/arguments/rlhf_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [simpo：RLHF 方法](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/arguments/rlhf_args.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### Swift 自带 tuner 注册

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [ADAPTER：Swift 自带 tuner 注册](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/tuners/mapping.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [LLAMAPRO：Swift 自带 tuner 注册](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/tuners/mapping.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [LORA：Swift 自带 tuner 注册](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/tuners/mapping.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [PROMPT：Swift 自带 tuner 注册](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/tuners/mapping.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [RESTUNING：Swift 自带 tuner 注册](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/tuners/mapping.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SCETuning：Swift 自带 tuner 注册](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/tuners/mapping.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SIDE：Swift 自带 tuner 注册](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/tuners/mapping.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [longlora：Swift 自带 tuner 注册](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/tuners/mapping.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [neftune：Swift 自带 tuner 注册](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/tuners/mapping.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [part：Swift 自带 tuner 注册](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/tuners/mapping.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [reft：Swift 自带 tuner 注册](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/tuners/mapping.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### Megatron CLI

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [export：Megatron CLI](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pt：Megatron CLI](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rlhf：Megatron CLI](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sft：Megatron CLI](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### Megatron Trainer

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [dpo：Megatron Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/pipelines/train/rlhf.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gkd：Megatron Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/pipelines/train/rlhf.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [grpo：Megatron Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/pipelines/train/rlhf.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kto：Megatron Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/pipelines/train/rlhf.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rm：Megatron Trainer](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/megatron/pipelines/train/rlhf.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### 官方可选功能与教程

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [AMD/ROCm 使用（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/AMD-support.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/AMD-support.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepseek v4（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/deepseek-v4.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/deepseek-v4.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [弹性训练（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/Elastic.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/Elastic.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Embedding 模型训练（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/Embedding.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/Embedding.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [代码任务 GRPO（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/GRPO-Code-Training.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/GRPO-Code-Training.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GRPO 训练（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/GRPO.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/GRPO.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [多模态 GRPO（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/GRPO-Multi-Modal-Training.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/GRPO-Multi-Modal-Training.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [MLLM Registration（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/MLLM-Registration.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/MLLM-Registration.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [More Best Practices（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/More-Best-Practices.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/More-Best-Practices.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Ascend 使用（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/NPU-support.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/NPU-support.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Qwen3_8 Best Practice（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/Qwen3_8-Best-Practice.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/Qwen3_8-Best-Practice.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Qwen3 Best Practice（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/Qwen3-Best-Practice.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/Qwen3-Best-Practice.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Qwen3 VL Best Practice（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/Qwen3-VL-Best-Practice.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/Qwen3-VL-Best-Practice.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Rapidly Training VL model（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/Rapidly-Training-VL-model.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/Rapidly-Training-VL-model.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Reranker 模型训练（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/BestPractices/Reranker.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/BestPractices/Reranker.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Architecture（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Customization/Architecture.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Customization/Architecture.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [自定义数据集（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Customization/Custom-dataset.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Customization/Custom-dataset.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [自定义模型（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Customization/Custom-model.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Customization/Custom-model.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Agent 多轮与工具交互（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Agent-support.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Agent-support.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Command line parameters（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Command-line-parameters.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Command-line-parameters.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [知识蒸馏（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Distillation.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Distillation.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [模型评估（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Evaluation.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Evaluation.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [合并、量化、导出与发布（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Export-and-push.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Export-and-push.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Frequently asked questions（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Frequently-asked-questions.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Frequently-asked-questions.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [CHORD（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/CHORD.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/CHORD.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [CISPO（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/CISPO.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/CISPO.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DAPO（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/DAPO.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/DAPO.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepeyes（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/deepeyes.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/deepeyes.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [entropy_mask（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/entropy_mask.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/entropy_mask.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [FIPO（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/FIPO.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/FIPO.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GSPO（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/GSPO.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/GSPO.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [REAL（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/REAL.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/REAL.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [REINFORCEPP（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/REINFORCEPP.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/REINFORCEPP.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [RLOO（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/RLOO.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/RLOO.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [router_replay（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/router_replay.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/router_replay.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SAPO（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/SAPO.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/SAPO.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [training_inference_mismatch（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/training_inference_mismatch.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/training_inference_mismatch.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [treepo（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/AdvancedResearch/treepo.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/AdvancedResearch/treepo.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gym_env（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/DeveloperGuide/gym_env.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/DeveloperGuide/gym_env.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [loss_types（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/DeveloperGuide/loss_types.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/DeveloperGuide/loss_types.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [multi_task（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/DeveloperGuide/multi_task.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/DeveloperGuide/multi_task.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [multi_turn（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/DeveloperGuide/multi_turn.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/DeveloperGuide/multi_turn.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [reward_function（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/DeveloperGuide/reward_function.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/DeveloperGuide/reward_function.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [reward_model（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/DeveloperGuide/reward_model.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/DeveloperGuide/reward_model.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GRPO 训练（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/GetStarted/GRPO.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/GetStarted/GRPO.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [推理与部署（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Inference-and-deployment.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Inference-and-deployment.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [预训练与监督微调（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Pre-training-and-Fine-tuning.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Pre-training-and-Fine-tuning.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Ray 分布式训练（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Ray.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Ray.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Reinforced Fine tuning（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Reinforced-Fine-tuning.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Reinforced-Fine-tuning.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [强化学习与偏好优化（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/RLHF.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/RLHF.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [样本采集（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Sample.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Sample.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Supported models and datasets（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Supported-models-and-datasets.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Supported-models-and-datasets.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [参数高效微调（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Use-tuners.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Use-tuners.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Ascend（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Megatron-SWIFT/Ascend.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Megatron-SWIFT/Ascend.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Command line parameters（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Megatron-SWIFT/Command-line-parameters.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Megatron-SWIFT/Command-line-parameters.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Custom Model（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Megatron-SWIFT/Custom-Model.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Megatron-SWIFT/Custom-Model.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GKD（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Megatron-SWIFT/GKD.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Megatron-SWIFT/GKD.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GRPO 训练（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Megatron-SWIFT/GRPO.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Megatron-SWIFT/GRPO.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Megatron LoRA（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Megatron-SWIFT/LoRA-Training.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Megatron-SWIFT/LoRA-Training.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Mcore Bridge（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Megatron-SWIFT/Mcore-Bridge.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Megatron-SWIFT/Mcore-Bridge.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Megatron 多模态模型（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Megatron-SWIFT/Multimodal-Model.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Megatron-SWIFT/Multimodal-Model.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Quick start（官方指南/扩展入口）](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Megatron-SWIFT/Quick-start.md) [2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Megatron-SWIFT/Quick-start.md) | 待验收 | 待验收 | 待验收 | 待验收 |

### 注册模型家族

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [aya：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [baichuan：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/baichuan.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [baichuan2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/baichuan.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [baichuan_m1：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/baichuan.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [bailing_hybrid：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [bailing_moe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [bert：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/bert.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [bge_reranker：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/baai.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [bluelm：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [c4ai：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [chatglm2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [chatglm3：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [chatglm4：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [chatglm4v：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [codefuse_codegeex2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/codefuse.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [codefuse_codellama：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/codefuse.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [codefuse_qwen：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/codefuse.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [codegeex4：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cogagent_chat：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cogagent_vqa：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cogvlm：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cogvlm2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cogvlm2_video：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dbrx：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepseek：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/deepseek.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepseek_janus：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/deepseek.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepseek_janus_pro：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/deepseek.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepseek_ocr：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/deepseek.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepseek_ocr2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/deepseek.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepseek_v2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/deepseek.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepseek_v3：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/deepseek.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepseek_v32：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/deepseek.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepseek_v4：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/deepseek.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepseek_vl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/deepseek.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepseek_vl2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/deepseek.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [devstral：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mistral.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [diffusion_gemma：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/gemma.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [doc_owl2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mplug.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dots1：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dots_ocr：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [emu3_chat：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/baai.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [emu3_gen：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/baai.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ernie4_5：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/baidu.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ernie4_5_moe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/baidu.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ernie_vl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/baidu.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [florence：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/microsoft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gemma：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/gemma.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gemma2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/gemma.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gemma3_text：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/gemma.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gemma3_vision：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/gemma.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gemma3n：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/gemma.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gemma4：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/gemma.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gemma4_unified：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/gemma.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gemma_emb：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/gemma.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gemma_reward：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/skywork.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [glm4：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [glm4_moe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [glm4_moe_lite：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [glm4v：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [glm4v_moe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [glm_edge：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [glm_edge_v：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [glm_moe_dsa：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [glm_ocr：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/glm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [got_ocr2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/stepfun.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [got_ocr2_hf：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/stepfun.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gpt_oss：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [grok：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [hunyuan：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [hunyuan_ocr：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/tencent.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [hunyuan_v1_dense：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [hy_v3：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [idefics3：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [internlm：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/internlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [internlm2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/internlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [internlm2_reward：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/internlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [internlm3：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/internlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [interns1：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/internlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [internvl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/internlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [internvl_chat：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/internlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [iquestcoder：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [jina_reranker_m0：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [keye_vl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [keye_vl_1_5：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kimi_k25：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/moonshot.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kimi_k3：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/moonshot.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kimi_vl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/moonshot.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ling：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llama：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llama.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llama3_1_omni：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llama.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llama3_2_reward：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/skywork.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llama3_2_vision：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llama.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llama3_llava_next：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llama3_llava_next_hf：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llama4：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llama.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava1_5_hf：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava1_6_mistral：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava1_6_mistral_hf：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava1_6_vicuna_hf：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava1_6_yi：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava1_6_yi_hf：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava_llama3_1_hf：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava_llama3_hf：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava_next_qwen：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava_next_qwen_hf：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava_next_video_hf：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava_next_video_yi_hf：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava_onevision1_5：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava_onevision_hf：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llava.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [longchat：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mamba：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mamba.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [megrez_omni：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [midashenglm：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mimo：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mimo_v2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minicpm：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minicpm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minicpm3：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minicpm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minicpm_chatml：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minicpm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minicpm_moe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minicpm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minicpmo：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minicpm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minicpmv：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minicpm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minicpmv2_5：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minicpm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minicpmv2_6：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minicpm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minicpmv4：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minicpm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minicpmv4_5：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minicpm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minicpmv4_6：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minicpm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minimax：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minimax.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minimax_m1：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minimax.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minimax_m2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minimax.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minimax_m3_vl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minimax.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minimax_vl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/minimax.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mistral：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mistral.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mistral3：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mistral.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mistral3_2506：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mistral.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mistral_2501：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mistral.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mistral_nemo：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mistral.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mixtral：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mistral.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [modelscope_agent：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [modern_bert：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/bert.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [modern_bert_gte：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/bert.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [modern_bert_gte_reranker：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/bert.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [molmo：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [molmo2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [molmoe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mplug_owl2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mplug.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mplug_owl2_1：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mplug.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mplug_owl3：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mplug.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mplug_owl3_241101：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mplug.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [muse_glimmer：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [nemotron_h：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/nvidia.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [olmoe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [openbuddy_llama：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/openbuddy.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [openbuddy_mistral：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/openbuddy.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [openbuddy_mixtral：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/openbuddy.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [orion：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ovis1_6：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ovis2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ovis2_5：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ovis_ocr2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [paddle_ocr：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/baidu.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [paddleocr_vl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/baidu.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [paligemma：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/gemma.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [phi2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/microsoft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [phi3：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/microsoft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [phi3_moe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/microsoft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [phi3_small：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/microsoft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [phi3_vision：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/microsoft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [phi4：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/microsoft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [phi4_multimodal：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/microsoft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pixtral：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [polylm：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen2_5_omni：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen2_5_prm：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen2_5_vl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen2_audio：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen2_gme：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen2_gte：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen2_moe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen2_reward：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen2_vl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3_5：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3_5_moe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3_asr：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3_emb：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3_moe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3_next：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3_omni_moe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3_reranker：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3_tts：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3_vl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3_vl_emb：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3_vl_moe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen3_vl_reranker：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen_audio：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [qwen_vl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/qwen.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sail_vl2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mllm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [seed_oss：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/seed.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [seggpt：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [skywork：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/skywork.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [step3_vl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/stepfun.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [step_audio：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/stepfun.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [step_audio2_mini：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/stepfun.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [telechat：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/telechat.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [telechat2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/telechat.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [unlimited_ocr：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/deepseek.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [valley：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/valley.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [wizardlm2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mistral.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [wizardlm2_moe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mistral.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [xcomposer2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/internlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [xcomposer2_4khd：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/internlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [xcomposer2_5：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/internlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [xcomposer2_5_ol_audio：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/internlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [xverse：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [xverse_moe：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [yi：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/yi.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [yi_vl：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/yi.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [youtu_llm：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [yuan2：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [zephyr：注册模型家族](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/model/models/mistral.py) | 待验收 | 待验收 | 待验收 | 待验收 |


每个已验收单元格都要求框架/集成/上游源码匹配、真实平台、零 fallback 增量、每个要求节点完整通过，以及独立 PyTorch 对照和数值断言审查。单卡结论不能扩展为整个芯片家族。

[Testing / 测试](testing.md) · [Capability discovery / 能力目录](upstream-guide.md) · [Benchmarks / 测速](benchmarks.md)

先更新范围和真实证据，再执行 `python tools/support_matrix.py --update`。主机通过不自动提升设备状态；字段格式见 support 记录说明。
