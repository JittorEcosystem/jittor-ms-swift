# 既有成果迁移

[English](legacy-migration.en.md) · [开发与维护](development.md)

本次从旧仓固定提交 `3e13e819eccb7ce42d8a7bb6de627c307254ec95`（前次迁移 `4bb0f4e341f380e3896fdcb0eabb3f617569fc40`）迁入历史资产，新仓基线为 `08f2f16bd9859d438d79567e0bf51ecc20c76251`。[迁入清单](../support/legacy-import.json)保留原文件 SHA256；历史索引中的 `repository_baseline` 与 `repository_recipe_versions` 描述旧仓当时状态，不能用作当前安装锁。本次只核对本地固定提交的资产，不重新验证仓库外原始记录，不运行设备实验。

保留当前 119 个官方任务模板、111 个测试源索引，以及 GRPO 的 TRL 0.26.2 / msgspec 0.19.0、独立 builtin loader 和 numeric prefix 奖励。历史资产不进入当前 `runtime_runs`；双语支持页与验证页继续由现有生成器维护。当前独立配置见 [GRPO 配方](../examples/grpo/README.md)。

## 已迁入

- [历史证据索引](../support/legacy-evidence.json)：四份有边界的结果、原始记录 SHA256、模型身份、底层依赖提交、版本差异和 11 算法待办。
- [CUDA SFT 配方](../examples/deepseek_v2_lite/legacy-sft-cuda.json)：从成功作业的实际命令提取参数，机器路径改为占位符。
- [原合成输入](../examples/deepseek_v2_lite/sft-input.jsonl)：保留原字节与 SHA256。
- [Qwen 与 Llama 历史目录](../support/legacy-qwen-llama.json)：核对 9 份代表性记录，其中 5 份涉及 Qwen；[tiny Qwen3 SFT 配方参数](../examples/qwen3/legacy-sft.json)保留 32 步和 checkpoint-16 恢复协议，原 runner/输入仍待移植。

Qwen/Llama 原始矩阵有 3,138 行，外部发现索引包含 682 个相关运行目录，其中有重试、诊断和失败；这些数字不是通过数。tiny Qwen2 Adapter 的公开三步训练/推理、tiny Qwen3 的功能性收敛恢复及 eager/beam2 推理分别保留原范围。Qwen3-0.6B 的 r22 manifest 只描述检查意图，尚未核终态，仍未验收。

旧 ORPO 双 NPU 的早期数值成功已被后续审计收窄：缺少每 rank 物理驻留与 forward 快照，日志实际为 Jittor 1.3.11.0。目标 2.0-refactor 验收已撤销，不恢复旧通过徽章。旧报告 L4 还可能指公开工作流，而非本仓 L4 性能，不能直接换算。

| 历史作业 | 已有证据 | 边界 |
|---|---|---|
| CUDA `136885` | 完整 Base BF16 固定输入前向、CUDA 驻留、零 fallback；记录的 logits 哈希与 oracle 相同 | 没有反向或生成验收 |
| CUDA `140827` | 官方 Swift CLI、完整冻结 Base、默认 PEFT 最后一层四投影 LoRA、一次更新、零 fallback | 不代表收敛、多 rank 或恢复 |
| Ascend `6890` | 同步 Swift Trainer LoRA 一步、梯度与更新范数、指定底座投影不变、零 fallback | 投影检查不等于完整底座逐字节检查 |
| Ascend `6912` | 默认异步的相同有界场景，记录实际异步批次与零 fallback | 不代表所有异步训练或算法通过 |

CUDA `140827` 默认 B=0 初始化下，四个 A 首步零梯度是预期；A 的参数变化可能来自 AdamW weight decay，不能据此宣称八个梯度均非零。`140966` 改过初始化，单列，不合并成默认配置通过。

原始日志、模型、checkpoint 和完整导出保留在仓库外。本机显式配置 `LEGACY_CUDA_STATE`、`LEGACY_ASCEND_STATE` 为原状态目录，再按索引相对路径和哈希查找；变量不负责安装或选择 runtime。

## 版本与后续工作

CUDA SFT 使用 Jittor `a2afaf13983dc9348cde9d51093cdbff1239a6ae` 与 Swift `e1417c0ac378df3dac37010f51ffaeedea9f2911`，不同于当前 pin。Ascend 后续候选 source-lock 记录 TRL 0.29.1、Transformers 4.57.6、Accelerate 1.15.0；不能把后续环境锁套给较早 SFT。

历史 case 均为 `current_repository_acceptance=false`、`acceptance_level=null`，不计入当前 `runtime_runs`。原任务等级不与本仓互换。

1. 核原始证据哈希，收取已有算法作业终态和首错。
2. 审查并移植 CUDA observer；按原 `scripts.sha256` 恢复 Ascend runner。当前 CUDA 配方仍依赖未迁入 observer，不能直接执行。
3. 外置机器路径，保留目标与默认初始化；失败和候选继续标未验收。
4. 在 Jittor/compat 核旧修复与当前 pin 的等效实现，只移植缺失且已验证的修改，不复制框架代码进本仓。
5. 独立候选环境核实际源码与依赖，不关闭来源保护，不用版本号代替源码身份。
6. 按真实变更补受影响验证，再依当前协议登记结果；多 rank 和完整恢复单独验收。

Ascend 专用运行器、逐 worker 证据、完整恢复和全套可移植算法脚本仍待迁移。两行合成输入用于一次更新检查，不是收敛数据集；直接延长一步配方不能建立收敛结论。
