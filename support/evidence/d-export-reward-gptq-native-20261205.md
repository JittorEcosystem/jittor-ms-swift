# D 组 reward GPTQ 导出：独立 PyTorch 原例基线

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。范围仅为原官方节点 [`tests/export/test_quant.py::test_reward_model`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。

该节点在独立 PyTorch、单张 NVIDIA RTX 4090 上按原断言完成 GPTQ 导出；官方 JUnit 为 1 通过、0 失败、0 错误、0 跳过。原测试源码和断言未改。D 组个人修复分支为此模型选用 slow SentencePiece tokenizer，并将 reward GPTQ 校准块限定为 8192 token；运行使用任务已有的 SentencePiece 0.2.0 兼容层。冻结模型权重及双语校准数据均有资产核验记录。

这是修复分支的独立 PyTorch 原例结果，不能视作当前 main 的 Jittor CUDA 支持。Jittor 候选的同节点原例、数值对照与适用的性能验收仍待独立通过。原始 JUnit、日志、哈希及既有失败记录保存在仓外。
