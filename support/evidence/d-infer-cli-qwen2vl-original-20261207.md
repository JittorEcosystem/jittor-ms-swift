# D 组 Qwen2-VL CLI 原节点：单轮 CUDA 功能

固定上游为 [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的 [`tests/infer/test_main.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py)。[验证明细](../../docs/validation-d-infer-cli-qwen2vl-original-20261207.md)列出两个原节点。

`test_cli_jinja` 的 Job `243440.0` 与默认模板 `test_cli` 的 Job `243442.0` 各在 cscg-qh06/s2 的一张 RTX 4090 上完成，均为 `pytest` 1 通过、Slurm `COMPLETED 0:0`。两者均加载固定版本 `ddf2be4f398218a8bd809b0d73c4bbe193c48f9e` 的 Qwen2-VL-7B-Instruct 五片权重，以预先冻结的 `Hello`、`exit` 交互，各产生非空回复 “Hello! How can I help you today?”。

固定源码缺少 `infer_backend` pytest fixture；本组私有桥选择原直接入口所示的 Transformers 后端，不改原测试函数。两个原节点没有数值断言。这里仅记文本单轮 CUDA 功能 L1；图像、数据集、独立 Jittor 对照、质量 L2 与性能 L4 均无通过信用。500 毫秒采样的进程树显存峰值各为 16,310 MiB，仅是下界。原日志与权重留在仓外；接受记录 SHA256 `d13e68c54c13147f32c6f7bdbf9f37caa6a8942eb3496d07a9d623e09240c89c`。
