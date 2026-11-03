# Ascend 历史适配交接（hw 专责）

## 目的与边界

本页为 Ascend 历史成果交接索引，区分历史运行证据、可复用源码和当前服务器状态。历史 Ascend 结果保留其原设备、框架版本、下游提交、模型与运行配置，不登记成当前 CUDA 通过，也不因旧结果改变当前 `support/` 验收状态。

本次接管没有启动训练、JIT、软件安装、作业变更或资产传输。原始模型、权重、缓存、数组和完整运行日志继续留在既有证据存储。

## 连接目标与当前可达性

- SSH 配置别名为 `cscg-hw00`。具体网络路由只保存在本地接管记录，不写入项目仓库。
- 2026-11-03 的只读盘点确认：8 张 Ascend 910B3，均报告 health OK；driver 与 `npu-smi` 为 25.5.1。系统 Python 3.9.9 未安装训练栈；实时作业与设备进程快照保留在本地 HW 工作台，不固化到公开项目文档。
- 旧 Ascend 历史根目录、代码 worktree 和 DeepSeek 状态目录已在服务器侧只读确认；对应绝对路径及不存在的旧路径只保存在本地接管记录，不放入项目仓库。当前权重/训练数据路径未确认，不推测、不上传。
- 原始历史 Swift/Jittor 脚本快照与结果索引已收录于 `examples/legacy/reusable/` 和 `support/legacy-*.json`；这不证明原始私有 Swift checkout 或全部模型资产仍在线。

## 已找回成果与可复用材料

已存在于 `examples/legacy/reusable/` 的迁移成果由提交 `7c84f5c` 收录，不重复复制：46 组历史资产、475 份经过筛选并附 SHA256 的源码快照，其中 81 份源自 Ascend。Ascend 源码只存在于 4 个资产组：

| 资产组 | 历史材料 | 使用边界 |
| --- | --- | --- |
| `reuse-40` | Swift Adapter、LLaMAPro、IA3 的 tiny 公开流程（5 份 Ascend 脚本） | 可复用固定初态、公开 CLI、冻结/梯度检查和恢复比较；不外推完整模型或多卡通过 |
| `reuse-41` | Swift 自有 Prompt、Part、ResTuning、Side 的旧流程（33 份） | 可复用配置与观察方法；各调优器、输入形状和入口边界分别保留 |
| `reuse-42` | BERT、T5、Mistral、TinyLlama 模型 fixture（11 份） | 仅复用测试 fixture 和加载方法；tiny 不代表真实权重 |
| `reuse-45` | DoRA、NEFTune 及尚未完成调优器的原生参考（53 份） | 可做实现参考；不能把原生/其他设备证据当成 Jittor Ascend 验收 |

源码快照与来源、字节数、SHA256 在 `examples/legacy/reusable/scripts.json`；资产用途和限制在 `examples/legacy/reusable/catalog.json` 与双语 README。不得将 `.source` 快照当作可直接运行的当前脚本。

## 已确认的历史结果

逐任务映射见 [`support/legacy-ascend-task-map.json`](../support/legacy-ascend-task-map.json)，由 `tools/build_legacy_ascend_task_map.py` 从官方 `support/tasks.json`、旧证据索引和复用资产索引生成。它为 151 个官方 example 任务逐条给出历史证据、可复用来源或“未找到可绑定记录”；16 个 CLI 导航项不作为官方 example 任务行。未映射仅表示当前这批留存索引没有确认记录，不表示其他归档位置一定不存在。

已经存入仓库的明确记录包括：

- `support/legacy-evidence.json`：15.7B DeepSeek 固定输入前向和冻结底座 LoRA 单步记录；具体限制写在各 case 中，均不是完整全参数训练验收。
- `support/legacy-qwen-llama.json`：tiny Qwen2 Adapter、tiny Qwen3 训练/生成、tiny Llama PEFT 恢复、GRPO、撤回验收的 ORPO 诊断，以及尚待核对的 DPO comparator 记录。每项保留其原观察和限制。
- `artifacts/cuda-adaptation-board/history/sources/ascend-current-matrix.md` 与 `ascend-historical-matrix.md`：更广的逐运行记录，包括真实入口、Slurm 作业、源码版本、设备和失败原因；原始大日志与产物不搬进仓库。

这些历史条目来自多个 Ascend worker。矩阵中的大量公开设备运行标为 `cscg-hw01`。对 `cscg-hw00` 的全文检索只找到一条特殊记录：曾误在登录节点启动核心编译，发现后发出 SIGINT；运行没有执行到测试，不构成通过。`/mnt/hw00tank` 是历史记录中的存储挂载名，不能据此认定作业运行在 `cscg-hw00`。

## 真实遗留项与后续顺序

1. 后续需要占用设备前，重新执行只读盘点并核对本人作业、设备进程与资源；本次快照只代表采集时状态，不代表可分配资源。
2. 对官方任务映射逐条确认历史材料的原始来源、硬件、提交和结论边界。当前明确的基础索引可复用，不需要重跑已完成配置。
3. 从已收录的 81 份 Ascend 源码快照按需引用；仅当现有快照或历史矩阵中没有、且确实需要的成果才新增归档。
4. 新的 Ascend 训练、JIT、环境变更、权重/数据下载或核心实现改动仍需先给具体方案并获确认。

工作台实时资源面板只显示最近一次只读 SSH 查询；查询失败时自动回到未知。资源数据与 CUDA 工作台分离，不读取或展示 CUDA 作业和 GPU 预算。设备进程占用与 Slurm 空闲状态分别显示，不能仅凭无本人 Slurm 作业断定 NPU 可立即使用。
