# D 组 Qwen2-VL 推理原节点：CUDA 功能范围

固定上游为 [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的 [`tests/infer/test_mllm.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_mllm.py)。[验证明细](../../docs/validation-d-infer-mllm-original-20261207.md)列出两个原节点和限制。

`test_infer` 在 cscg-qh06/s2 的一张 RTX 4090 上运行原函数，Job `243418.0` 完成文本和图像各一条非空响应，`pytest` 1 通过。`test_stream` 在同节点另一张 RTX 4090 上由 Job `243429.0` 完成，`pytest` 1 通过；原函数两次只消费文本流，没有消费图像流，因此不能把它记作图像流通过。两次均使用固定 Qwen2-VL-7B-Instruct 五片权重，模型版本为 `ddf2be4f398218a8bd809b0d73c4bbe193c48f9e`。

固定源码没有定义 pytest 所需的 `engine` 与 `infer_requests` fixture；本组私有桥与原直接入口一致，选择 Transformers 后端，不改测试函数和请求。计算节点的 HTTP 代理不可用，`test_infer` 的原图像 URL 在 Swift 传输边界由先前从该 URL 获取、SHA256 验证的 813,102 字节 PNG 提供。这个结果是带精确字节传输适配的 CUDA 功能 L1；不证明计算节点能从远端 URL 取图，也不证明独立 Jittor 对照、质量 L2 或性能 L4。流式原函数留下未消费协程警告。原始日志和模型留在仓外；接受记录 SHA256 为 `3b3673870e4291f4833ab83361e3cff2c6d9adb07db7bfeca0a9e9fe7d319b0b`。
