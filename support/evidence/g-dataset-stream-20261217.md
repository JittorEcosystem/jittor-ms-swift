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

## 冻结缓存解码的 CUDA L2

复用上面两次原例 L1。数值对照使用 Qwen2-7B-Instruct 版本 `39693e977abe9d530648468641ad032a02ba93f7`、Transformers 4.56.2、BF16、SDPA 和种子 42。以下各 Step 均在 cscg-qh04 使用单张 RTX 4090。

280596.0 已保存完整 PyTorch 参照，候选在缓冲区检查时停止。339 个参数的名称、形状、类型与转 FP32 后的数值摘要均一致。280612.0 在主机初始化 64 个 FP32 RoPE 频率后转 CUDA，复现原生摘要。索引 37 的幂和倒数各差一个 FP32 末位单位，频率差为 2.91e-11。

280619.0 使用 [Jittor d3d164c79](https://github.com/King-Wood-Shen/jittor/commit/d3d164c798659cf342ec3d578a787483d8fe5630)。解码前将已核验的参照频率写入原非持久缓冲区，保持对象和别名关系，参数和缓冲区摘要均一致。使用原十条提示共 280 个词元，对留存原生回复重新分词并逐条补结束词元，十条均可无损解码。按顺序核对输入 ID、掩码和位置 ID，逐步检查缓存长度。

2829 个位置的 430189056 个全词表分数转 FP32 后均有限且逐值一致。预设 atol 和 rtol 均为 0.01，最大绝对误差为零，零值位置和最高分词元 ID 一致，候选回退为零。本次 L2 仅覆盖冻结轨迹上的下一词元分数。原采样词元 ID 未留存，独立采样、默认缓冲区初始化和端到端完整验收仍未覆盖。纯推理无需反向、训练及恢复，原例无性能要求。

| Step | JSON SHA-256 |
|---|---|
| 280596.0 PyTorch | `61ea33e55dc8b109fa2d82be018ce2784b69bdaeecf1b14081dfb544c4edf2e0` |
| 280596.0 Jittor | `f2cb54450bf0b194d497c32e6f2e8ee0bc0990cc0cf7591e049f6d10aab4cc3c` |
| 280612.0 RoPE | `897c79021144f67c5210a158ff45be718fc9d92e1d971b0a9fcd19090330503a` |
| 280619.0 Jittor | `c804b79fe29fd11dda568728a06e8ff9f58c6d4c4ea060fd576cab46d89ffafe` |
