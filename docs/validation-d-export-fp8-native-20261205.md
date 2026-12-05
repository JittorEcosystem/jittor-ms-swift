# D 组官方 FP8 原例验证边界

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，原节点 [`tests/export/test_quant.py::test_fp8`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。[公开支持记录](../support/evidence/d-export-fp8-native-20261205.md)只登记本节点的独立 PyTorch 基线。

| 验收项 | 当前证据 |
|---|---|
| 独立 PyTorch 原官方节点 | 单张 NVIDIA RTX 4090；原断言 1/1 通过，0 失败、0 错误、0 跳过 |
| Jittor CUDA 原例与适用 L1–L4 | 待独立验收；不据 PyTorch 基线计通过 |

交互输入由运行器固定提供，原测试源码和断言未改。原始 JUnit、日志与资产校验哈希留在仓外。其他 D 组节点各自独立验收，既有失败记录不因本次通过而改写。
