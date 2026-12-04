# D 组 FP8 导出：独立 PyTorch 原例基线

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。范围仅为原官方节点 [`tests/export/test_quant.py::test_fp8`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。

该节点在独立 PyTorch、单张 NVIDIA RTX 4090 上按原断言运行，官方 JUnit 为 1 通过、0 失败、0 错误、0 跳过。运行涵盖 FP8 导出、模型加载及交互式推理。原测试源码和断言未改；运行器为交互输入提供固定的 `Hello` 与 `exit`，使原流程正常结束。模型资产在运行前完成校验。

此结果只确认独立 PyTorch 原例的单卡基线。Jittor 候选的同节点原例、数值对照与适用的性能验收尚无通过证据，不能由此取得 Jittor CUDA 支持信用。原始 JUnit、日志、资产核验及哈希留在仓外；既有失败记录保留。
