# D 组官方 reward GPTQ 原例验证边界

> 2026-12-10原32768当前更新：完整导出功能通过，新产物冻结500质量未过，见[当前验证](validation-d-reward-original32768-20261210.md)。下列保留旧限定配置记录，其中8192块产物质量与原32768分开。

## 历史限定配置记录

> 2026-12-08 更新：本文下列 L2 失败属于旧产物。固定修复产物已按相同 500 对预算通过，见[新验收](../support/evidence/d-reward-gptq-fixed-500-20261208.md)。历史失败及默认核心未合入边界保留。

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，原节点 [`tests/export/test_quant.py::test_reward_model`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。[公开支持记录](../support/evidence/d-export-reward-gptq-native-20261205.md)说明固定修复分支与资产范围。

| 验收项 | 当前证据与边界 |
|---|---|
| 独立 PyTorch 原官方节点 | 单张 NVIDIA RTX 4090；原断言 1/1 通过，0 失败、0 错误、0 跳过 |
| Jittor CUDA 候选原官方节点 | 另一张 RTX 4090 上独立执行；原断言 1/1 通过，0 失败、0 错误、0 跳过；生成 GPTQ 模型权重、配置和 tokenizer |
| L1 功能 | 仅限此原例在固定个人修复分支上的 GPTQ 导出，通过 |
| L2 数值与质量 | 冻结 500 对：独立 PyTorch 参考准确率 0.726，修正量化格式后的 native/Jittor 候选 0.716/0.714；配对 bootstrap 准确率差下界 -0.024，低于预定 -0.02 门槛；未通过 |
| L3 轨迹或恢复 | 原例仅导出，不含训练、优化器或恢复断言，不适用 |
| L4 同步性能 | 原例不含性能断言，当前用户未要求本原例性能比较，D 组公开记录无加速或省显存声明；依 CUDA 验收 v2 条件规则有理由不适用。未做性能测量，不计通过 |

一对冻结排名分歧输入另做同产物重复性窄诊断：native 与 Jittor 各自的 chosen/rejected 分数重复三次均与原冻结分数相同。此结果只涉及这一对输入，不能证明全部 500 对的推理确定性或导出差异的原因，也不改变上表 L2 未通过的结论。

原测试源码和断言未改。reward tokenizer、校准块及 CUDA 13 CUB 兼容修复仍在个人分支，尚未并入 main；当前 main 的代码支持状态不由这份候选结果外推。原始 JUnit、日志、资产哈希、导出文件哈希以及前两次 Jittor 首错保存在仓外。其他 D 组节点各自独立验收。
