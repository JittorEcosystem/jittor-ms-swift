# mistralai/Ministral-3-8B-Reasoning-2512 · 同卡 CUDA 推理测量 · L4

`tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`

PyTorch 2.13.0+cu130 · `292585.0` → Jittor (torch API 2.0.2) · `292585.1` · cscg-qh04 · 1 × RTX 4090 · Transformers 5.7.0

两个 Step 使用同一张卡。每次深拷贝请求，设种子 42，在推理前后同步 CUDA。各请求预热两次，再测五次，取耗时中位数和框架分配峰值的最大值。所有回复摘要与 L2 一致，双端原断言通过。

| 模板与请求 | 原生秒 | Jittor 秒 | 耗时比 | 原生字节 | Jittor 字节 | 峰值比 |
|---|---:|---:|---:|---:|---:|---:|
| swift 1 | 6.742383 | 9.502381 | 1.409351 | 18159109632 | 18092549632 | 0.996335 |
| jinja 2 | 6.588242 | 9.467382 | 1.437012 | 18159109632 | 18092549632 | 0.996335 |

耗时比与峰值比分别满足 3 倍和 2 倍上限。FlashAttention 命中 60928 次，无缺失，后端零回退。扩展摘要未变。范围仅限 L2 输入和私有依赖修复，不增加默认配置或整项验收计数。

[L1](b-astra2-ministral-reasoning-20261220.md) · [L2](b-astra2-ministral-reasoning-l2-20261223.md) · [JSON](b-astra2-ministral-reasoning-l4-20261223.json)
