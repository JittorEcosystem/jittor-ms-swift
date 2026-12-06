# D 组官方 BERT GPTQ 原例验证边界

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，原节点 [`tests/export/test_quant.py::test_bert`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。[公开支持记录](../support/evidence/d-export-bert-gptq-original-20261205.md)保留相同范围。

| 验收项 | 当前证据 |
|---|---|
| 独立 PyTorch 原官方节点 | 冻结单卡基线 1/1 通过，按精确模型、数据、源码与设备复用 |
| Jittor CUDA 候选原官方节点 | 单张 NVIDIA RTX 4090；原断言 1/1 通过，0 失败、0 错误、0 跳过 |
| 独立任务质量 L2 | 冻结 500 条留出集：合并模型 436/500、PyTorch GPTQ 434/500、Jittor GPTQ 443/500；Jittor 额外准确率下降 -0.018，配对单侧 95% 上界 -0.008，满足预定 0.01 预算；回退 0。仅该冻结集限定通过 |
| 数值逐值一致 | 两路 GPTQ 有 11 条预测标签不同，logits 相对 L2 距离约 0.073；未验收逐值或张量一致 |
| 训练或恢复 L3 | 原导出节点无训练或恢复断言，不适用 |
| 同步性能 L4 | 不适用：原官方节点无性能断言，当前用户范围仅要求适用层次，且本记录不宣称更快或更省显存；依 [CUDA 适配验收 v2](testing.md#cuda-acceptance-v2) 的条件规则，不计 L4 通过 |

另一冻结 500 条诊断集的额外准确率下降为 0.004、配对上界 0.014，超过 0.01 预算，原先“证据不足”结论保留。留出集只对预先固定的样本和质量指标有效。原始 JUnit、日志、逐条预测、资产核验与哈希留在仓外；其他 D 组节点分别验收。
