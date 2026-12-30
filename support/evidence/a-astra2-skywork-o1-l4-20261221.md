# AI-ModelScope/Skywork-o1-Open-Llama-3.1-8B · 同卡 CUDA 推理测量 · L4

`tests/test_align/test_template/test_llm.py::test_skywork_o1` · `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`

PyTorch 2.13.0+cu130 · `287175.0` → Jittor 2.0.2 · `287175.1` · cscg-qh04 · 1 × RTX 4090 · Transformers 4.51.3

两个 Step 使用同一张卡。每次深拷贝请求，设种子 42，在推理前后同步 CUDA。各请求预热两次，再测五次，取耗时中位数和框架分配峰值的最大值。所有回复摘要与 L2 一致，双端原断言通过。

| 模板与请求 | 原生秒 | Jittor 秒 | 耗时比 | 原生字节 | Jittor 字节 | 峰值比 |
|---|---:|---:|---:|---:|---:|---:|
| swift 1 | 3.021442 | 5.117125 | 1.693604 | 16112252416 | 16108163584 | 0.999746 |

耗时比与峰值比分别满足 3 倍和 2 倍上限。FlashAttention 命中 28672 次，无缺失，后端零回退。扩展摘要未变。范围仅限 L2 输入和私有依赖修复，不增加默认配置或整项验收计数。

[L1](a-astra2-skywork-o1-20261221.md) · [L2](a-astra2-skywork-o1-20261221.md) · [JSON](a-astra2-skywork-o1-l4-20261221.json)
