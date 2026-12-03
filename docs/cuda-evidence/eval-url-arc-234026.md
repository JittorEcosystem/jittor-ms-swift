# 在线服务评估的 ARC 全量 CUDA 验证

2026-12-03，Slurm Step `234026.0` 在单张 RTX 4090 上执行固定版本的官方 `demo.py`，耗时 1 小时 17 分 53 秒，状态 `COMPLETED`，退出码 `0:0`。EvalScope 评完两个官方测试子集，3,548 条聊天补全请求均返回 HTTP 200。部署进程的回退计数在启动和逐请求审计时均为 0。 [固定版官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/eval_url/demo.py)

| 子集 | 样本数 | 准确率 |
| --- | ---: | ---: |
| ARC-Easy | 2,376 | 62.46% |
| ARC-Challenge | 1,172 | 46.33% |
| ARC | 3,548 | 57.13% |

## 运行配置与验证范围

官方脚本原文件由任务运行器执行。评测使用 Qwen2.5-0.5B-Instruct、BF16、32,768 上下文和单卡，EvalScope 1.14.1 按默认 0-shot 选择两个子集的 `test` split，批大小为 16。模型和数据使用原资产的离线副本。

任务局部运行时使用 Jittor 2.0.2、vLLM 0.29.0、CUDA 13.0.88、eager 模式和 Triton Attention。运行器接入已验证的 checkpoint RNG 接口，按 EvalScope 自带映射解析 Swift 的 `SERVICE` 常量，并保留 Swift HTTP 处理函数的原始签名以记录真实请求。上述配置覆盖这个官方工作流。独立原生 PyTorch 的 logits 对照覆盖两条 GSM8K 提示。 [GSM8K 工作流与数值证据](eval-url-gsm8k-qwen25-l2-local.md)

## 归档校验值

评测报告、请求审计和完整运行日志保存在集群证据目录，归档一致性校验通过。

| 文件 | SHA-256 |
| --- | --- |
| `demo.py` | `24b8e2e0c345d175dd3cb480456e045be90a31dc8b2217f83df081c70af72984` |
| `demo-gate.json` | `8d151cc6981dade1a5a70219ccd3d049f5b5ad04ebc91003f851f2d7d784952c` |
| `arc.json` | `d19dea75a31f19b983c740a75d73d14f63789a7be817dd4ecab646c361c79ee9` |
| `persisted-manifest.json` | `9aba21880fd4b80cec733362b811c6c3c6ea70731dc84e5282905f0ef1478b2e` |

[English evidence](eval-url-arc-234026.en.md) · [验证记录](../validation.md#examples-eval-eval-url)
