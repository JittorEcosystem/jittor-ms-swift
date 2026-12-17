# Qwen2-7B 数据集流式推理 CUDA L1

[`tests/infer/test_main.py::test_dataset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py#L18) · `Qwen/Qwen2-7B-Instruct` · `AI-ModelScope/alpaca-gpt4-data-zh#10`

原例使用 Transformers 后端，按原配置流式处理 10 条冻结输入。原生 PyTorch 与 Jittor 各使用一张 RTX 4090，均完成 10 条请求，JUnit 各 1 项通过，无失败、错误或跳过。Jittor 首次启动 268957.0 在加载模型前因 jit_utils 重建退出，同一作业重启后通过，未使用 fallback。原例没有数值断言。本次只登记 L1，不增加完整验收数。

| 后端 | Step | JUnit SHA256 |
|---|---|---|
| PyTorch | `247520.0` | `9dbbbe9e6bfb6b5b93400cd50df42002b0ca26c3d7281e71bbc48fe31808b6bf` |
| Jittor | `268957.1` | `15ca6d3223e5f8220b3fbae8fe84d720a882ed41f1a74e3e4abc9843db8ff1fa` |
