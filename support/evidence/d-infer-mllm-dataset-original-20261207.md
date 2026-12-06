# D 组 Qwen2-VL 千图推理原节点：CUDA 功能范围

固定上游为 [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的 [`tests/infer/test_main.py::test_mllm_dataset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py)。[验证明细](../../docs/validation-d-infer-mllm-dataset-original-20261207.md)保留原配置与证据边界。

Job `243499.0` 在 cscg-qh06/s2 的一张 RTX 4090 上运行固定原函数：Qwen2-VL-7B-Instruct、`modelscope/coco_2014_caption:validation#1000`、`stream=True`。原 pytest `1 passed`，1000 条 JSONL 输出与冻结请求逐行一致；Slurm 根作业和数字 Step 均 `COMPLETED 0:0`。五片模型权重对应固定版本 `ddf2be4f398218a8bd809b0d73c4bbe193c48f9e`。

本次在私有传输边界以冻结的 8000 行原 Arrow 替代 Hub 读取，并为相同 URL 提供逐图核验的 JPEG 字节；固定测试函数、模型、数据集写法和原断言未改。图片桥记录 1000 次请求、1000 个唯一 URL。这是该原节点在离线传输适配范围内的 CUDA 功能 L1，不证明计算节点实时访问远端数据或图片，也不证明独立 Jittor 对照、质量 L2 或性能 L4。仓外接受原件 SHA256：`2759cab3899aa1d957ab4aad1ad97b2e75980f83002c12ae49487cb77e22138d`。
