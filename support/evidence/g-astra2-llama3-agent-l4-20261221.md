# LLM-Research/Llama-3.2-3B-Instruct · 同卡 CUDA 推理测量 · L4

`tests/test_align/test_template/test_agent.py::test_llama3` · `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`

PyTorch 2.11.0+cu130 · `287183.0` · Jittor 2.0.2 · `287183.0` · cscg-qh04 · 1 × RTX 4090 · Transformers 4.48.3

两端进程在同一个 Step 内使用同一张卡。每次深拷贝请求，设种子 42，在推理前后同步 CUDA。各请求预热两次，再测五次，取耗时中位数和框架分配峰值的最大值。所有回复摘要与 L2 一致，双端原断言通过。

| 模板与请求 | 原生秒 | Jittor 秒 | 耗时比 | 原生字节 | Jittor 字节 | 峰值比 |
|---|---:|---:|---:|---:|---:|---:|
| swift 1 | 0.518962 | 0.847118 | 1.632331 | 6489715200 | 6480727040 | 0.998615 |
| swift 2 | 1.550783 | 2.534402 | 1.634272 | 6501703680 | 6495672832 | 0.999072 |

耗时比与峰值比分别满足 3 倍和 2 倍上限。FlashAttention 命中 20384 次，无缺失，后端零回退。扩展摘要未变。范围仅限 L2 输入和私有依赖修复，不增加默认配置或整项验收计数。

[L1](g-agent-l1-20261217.md) · [L2](g-astra2-llama3-agent-l2-20261221.md) · [JSON](g-astra2-llama3-agent-l4-20261221.json)
