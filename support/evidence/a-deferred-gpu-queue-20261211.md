# A146 GPU受阻项与剩余队列

这是执行队列与逐节点验收复用快照。A组146条责任标识完整保留；141个已收集节点与5条收集受阻标识分别记录。

## 队列分布

| 队列状态 | 标识数 |
|---|---:|
| 复用已验收证据 | 42 |
| CPU-only暂停补测 | 8 |
| 不安排新GPU作业 | 30 |
| 已后置，仍未完成 | 13 |
| 剩余前置核查／执行队列 | 53 |

30条不安排新GPU作业的标识包含不同上游、主机及控制流情况，不能统称为30条官方skip。两条SDAR合并验收后完整GPU节点36→38，剩余未完成72→70；L1–L4及已收集用例计数不重复增加。

## 后置项及恢复条件

| 节点标识后缀 | 已记录阻塞／恢复条件 |
|---|---|
| `test_yufeng_xguard` | 255723.0同卡L4测量已通过离线修复后比较；Job FAILED1:0保留。仅剩既有raw-logit L2缺项，不再等待固定卡位。 |
| `test_full_sft_minimal` | 一步L3需18GiB持久空间；用户后置。255396.0仅为已完成诊断。 |
| `test_grpo_minimal` | 混设备concat首错未完成有证据支持的修复。 |
| `test_cls.py::test_llm` | 新L2采集入口待确认；现有saved_tensors_hooks不执行回调。 |
| `test_embedding.py::test_embedding` | Native Flash动态ABI及完整110更新/22次保存的资源待验证。 |
| `test_train_eval_loop` | EvalScope真实评估失败；隔离SDK依赖方案待确认。 |
| `tests/megatron/test_embedding.py` | TP2和TE/MCore运行时未就绪；双卡后置。 |
| `test_unsloth` | TorchVision扩展加载首错及跨backend生命周期问题未修复。 |
| `tests/megatron/export/test_export.py`（5条） | 已实际执行无GPU收集预检，缺少`megatron`模块；0条收集成功，恢复真实兼容运行时后再收集。 |

完整node ID、全部146条队列状态、剩余57条顺序、责任清单身份和仓外回执校验值见[机器可读队列](a-deferred-gpu-queue-20261211.json)。

优先按用卡数、同配置峰值显存、依赖／资产齐备程度及预计准备＋执行时长排序，剩余顺序仅作同级排序。核对原压力、持久空间和节点本地scratch后，仅执行GPU缺失阶段，并登记实际Slurm Step和卡数。前置受阻则记录后继续下一项，保留原断言与已过阶段，原始日志和大资产留在仓外。

较早完成的255396.0使用1张RTX4090，仅为219-token Native K投影诊断；不授予官方L1/L2/L3/L4通过，也未关闭原训练批次的数值缺项。

最近诊断已终态：256155.0，1张4090，完整梯度和掩码逐字节一致；原范数断言及Job FAILED1:0保留。诊断不计官方通过，等待比较合约决策，继续其他缺项。

Qwen3分层诊断256229.0已COMPLETED0:0（1张4090），原参考均复现，embedding一致，首差第0块。诊断不计通过；已确认下一步仅重放37-token第0块和11份权重，准备完成再申请GPU。

已关闭两项：β5／β1原例的当前L1/L2与同版本L4已按原断言合并验收；只复用，不新增GPU作业。见[完整证据](a-sdar-beta5-beta1-complete-20261211.md)。

三条SDAR token-mean／gate／metric-key在256682.0补齐明确限定L4，复用253671.0原例L1/L2。现A完整CUDA41、剩余67；前置核查／执行队列54。见[完整验收](a-sdar-three-complete-20261212.md)。

β3聚合节点经独立完整梯度解析审计闭合质量缺口，复用既有性能，未新增GPU。现A42、剩余66、前置核查／执行53；旧256155失败保留。见[阶段审计](a-sdar-modes-complete-20261212.md)。
