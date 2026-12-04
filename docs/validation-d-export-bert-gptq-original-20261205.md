# D 组官方 BERT GPTQ 原例验证边界

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，原节点 [`tests/export/test_quant.py::test_bert`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。[公开支持记录](../support/evidence/d-export-bert-gptq-original-20261205.md)保留相同范围。

| 验收项 | 当前证据 |
|---|---|
| 独立 PyTorch 原官方节点 | 冻结单卡基线 1/1 通过，按精确模型、数据、源码与设备复用 |
| Jittor CUDA 候选原官方节点 | 单张 NVIDIA RTX 4090；原断言 1/1 通过，0 失败、0 错误、0 跳过 |
| 独立数值 L2 | 冻结验证集三路产物对照尚未完成，不计通过 |
| 训练或恢复 L3 | 原导出节点无训练或恢复断言，不适用 |
| 同步性能 L4 | 未验收，不计通过 |

本页只确认两个独立运行的原例功能结果，不把导出完成等同于数值质量或性能通过。原始 JUnit、日志、资产核验与哈希留在仓外；其他 D 组节点分别验收。
