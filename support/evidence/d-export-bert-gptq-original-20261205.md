# D 组 BERT GPTQ 导出：原官方功能节点

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。范围仅为原官方节点 [`tests/export/test_quant.py::test_bert`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。

同一冻结模型和数据在独立 PyTorch 基线与 Jittor CUDA 候选中分别运行原断言；两次官方 JUnit 均为 1 通过、0 失败、0 错误、0 跳过。Jittor 候选获单张 NVIDIA RTX 4090，完成合并及 GPTQ 导出。候选使用 D 组独立工作树和私有缓存；原测试源码与断言未改。

此记录只覆盖原例功能路径。导出产物的独立加载、回退计数、冻结数据数值质量及适用的同步性能尚在单独验收，不能由原例 1/1 推定 L2 或 L4 通过。原始 JUnit、日志、资产哈希与已有基线证据留在仓外。
