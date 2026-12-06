# D 组官方千图推理验证边界

固定源码：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的 [`tests/infer/test_main.py::test_mllm_dataset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py)。[支持证据](../support/evidence/d-infer-mllm-dataset-original-20261207.md)保留相同范围。

| 原节点 | 真实 CUDA 结果 | 范围 |
|---|---|---|
| `test_mllm_dataset` | Job `243499.0`，cscg-qh06/s2，1 张 RTX 4090，`cpu8,mem64G,gpu1`；`1 passed, 1 warning in 3764.83s`；根作业和数字 Step `COMPLETED 0:0`；1000 行 JSONL 与冻结请求逐行零误差 | 固定 7B 原体、原数据集写法和流式配置；冻结 Arrow 与同 URL JPEG 私有离线传输适配 |

固定 Qwen2-VL-7B-Instruct 五片权重版本为 `ddf2be4f398218a8bd809b0d73c4bbe193c48f9e`。固定 Swift loader 在冻结的 8000 行原 Arrow 上按原顺序选出 1000 条请求；图片桥返回事先核验的同 URL JPEG，记录 `requests=1000 unique=1000`。原测试函数及断言未改。完整结果验证器核对 1000 行、零误差；原日志记录 1000 条回复。实际设备 UUID 为 `GPU-3250e799-714f-2b11-3dab-5200f92d28f9`。500 毫秒进程树采样显存峰值 17,842 MiB，是瞬态峰值下界。

此处只接受离线传输适配范围内的 CUDA 功能 L1；计算节点实时远端数据集及图片下载、独立 Jittor 对照、质量 L2 和性能 L4 未通过。训练恢复 L3 不适用。仓外完整接受原件 SHA256 为 `2759cab3899aa1d957ab4aad1ad97b2e75980f83002c12ae49487cb77e22138d`。
