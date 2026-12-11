# A146 GPU受阻项与剩余队列

这是执行队列快照，不是新的验收结果。A组146条责任标识完整保留；141个已收集节点与5条收集受阻标识分别记录。

## 队列分布

| 队列状态 | 标识数 |
|---|---:|
| 复用已验收证据 | 36 |
| CPU-only暂停补测 | 8 |
| 不安排新GPU作业 | 30 |
| 已后置，仍未完成 | 15 |
| 剩余前置核查／执行队列 | 57 |

30条不安排新GPU作业的标识包含不同上游、主机及控制流情况，不能统称为30条官方skip。本次不调整完整节点、L1–L4或已收集用例计数。

## 后置项及恢复条件

| 节点标识后缀 | 已记录阻塞／恢复条件 |
|---|---|
| `test_yufeng_xguard` | 卡号配对受阻；新同分配配对入口待确认。 |
| `test_full_sft_minimal` | 一步L3需18GiB持久空间；用户后置。255396.0仅为已完成诊断。 |
| `test_grpo_minimal` | 混设备concat首错未完成有证据支持的修复。 |
| `test_cls.py::test_llm` | 新L2采集入口待确认；现有saved_tensors_hooks不执行回调。 |
| `test_embedding.py::test_embedding` | Native Flash动态ABI及完整110更新/22次保存的资源待验证。 |
| `test_train_eval_loop` | EvalScope真实评估失败；隔离SDK依赖方案待确认。 |
| `test_matches_reference_default_beta` | 保留旧版限定L4；当前版本观察方案待确认。 |
| `test_matches_reference_other_beta` | 同上，不能把不同源码阶段合并成完整通过。 |
| `tests/megatron/test_embedding.py` | TP2和TE/MCore运行时未就绪；双卡后置。 |
| `test_unsloth` | TorchVision扩展加载首错及跨backend生命周期问题未修复。 |
| `tests/megatron/export/test_export.py`（5条） | 已实际执行无GPU收集预检，缺少`megatron`模块；0条收集成功，恢复真实兼容运行时后再收集。 |

完整node ID、全部146条队列状态、剩余57条顺序、责任清单身份和仓外回执校验值见[机器可读队列](a-deferred-gpu-queue-20261211.json)。

按剩余顺序核对精确模型／数据、依赖、原压力、持久空间和节点本地scratch，条件齐备后仅执行GPU缺失阶段，并登记实际Slurm Step和卡数。前置受阻则记录后继续下一项，保留原断言与已过阶段，原始日志和大资产留在仓外。

最近完成的255396.0使用1张RTX4090，仅为219-token Native K投影诊断；不授予官方L1/L2/L3/L4通过，也未关闭原训练批次的数值缺项。
