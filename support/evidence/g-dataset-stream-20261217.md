# Qwen2-7B 数据集流式推理 CUDA L1

[`tests/infer/test_main.py::test_dataset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py#L18) · `Qwen/Qwen2-7B-Instruct` · `AI-ModelScope/alpaca-gpt4-data-zh#10`

原例使用 Transformers 后端，按原配置流式处理 10 条冻结输入。原生 PyTorch 与 Jittor 各使用一张 RTX 4090，均完成 10 条请求，JUnit 各 1 项通过，无失败、错误或跳过。Jittor 首次启动 268957.0 在加载模型前因 jit_utils 重建退出，同一作业重启后通过，未使用 fallback。原例没有数值断言。本次只登记 L1，不增加完整验收数。

| 后端 | Step | JUnit SHA256 |
|---|---|---|
| PyTorch | `247520.0` | `9dbbbe9e6bfb6b5b93400cd50df42002b0ca26c3d7281e71bbc48fe31808b6bf` |
| Jittor | `268957.1` | `15ca6d3223e5f8220b3fbae8fe84d720a882ed41f1a74e3e4abc9843db8ff1fa` |

## 首个分歧词元

280504.0 在候选消息多出两个空元数据字段时停止。确认两者均为空后，280536.0 暴露观察脚本的词表大小假设错误。修正后按已核验的 7B 模型配置比较全部 152064 个词表项。这两次错误均发生在官方测试之外。

280540.0 在 cscg-qh04 单张 RTX 4090 上用时 1353 秒。根据两份原例 JSONL，重建系统提示、用户输入和回复首个分歧词元之前的共同前缀。十条提示合计 280 个词元，共同回复前缀长度为 0 至 12。

两端使用 Transformers 4.56.2、BF16 和 SDPA，每条上下文各做一次无缓存前向。末位置 1520640 个分数和十个最高分词元 ID 全部一致，候选后端回退为零。此次未复现历史采样或完整缓存解码，十条原例回复全文均存在差异。

SHA-256 (NPY) `45643f804c3de5d73b090783dd8d00677735cb0f254735263b9eeb181f774676`
