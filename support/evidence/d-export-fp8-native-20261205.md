# D 组 FP8 导出：独立原例与 Jittor CUDA 候选

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。范围仅为原官方节点 [`tests/export/test_quant.py::test_fp8`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。

独立 PyTorch 基线与 Jittor CUDA 候选分别在单张 NVIDIA RTX 4090 上按原断言运行，官方 JUnit 均为 1 通过、0 失败、0 错误、0 跳过。两次运行都涵盖 FP8 导出、模型加载及交互式推理；模型资产在运行前完成校验。原测试源码与断言未改；运行器为交互输入提供固定的 `Hello` 与 `exit`。这一条固定输入的可见回复文本相同。

这只确认两条独立原例的功能路径及单条输入的文本观察。独立多输入数值 L2 和适用的同步性能 L4 尚未验收，不由单条回复推定数值或性能一致。原始 JUnit、日志、资产核验及哈希留在仓外；既有失败记录保留。
