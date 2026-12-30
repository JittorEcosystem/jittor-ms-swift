# OpenBMB/MiniCPM-o-2_6 · 同卡 CUDA 推理测量 · L4

`tests/test_align/test_template/test_vision.py::test_minicpmo` · `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`

PyTorch 2.13.0+cu130 · `284289.0` → Jittor 2.0.2 · `284289.1` · cscg-qh04 · 1 × RTX 4090 · Transformers 4.51.3

两个 Step 使用同一张卡。每次深拷贝请求，设种子 42，在推理前后同步 CUDA。各请求预热两次，再测五次，取耗时中位数和框架分配峰值的最大值。所有回复摘要与 L2 一致，双端原断言通过。

| 模板与请求 | 原生秒 | Jittor 秒 | 耗时比 | 原生字节 | Jittor 字节 | 峰值比 |
|---|---:|---:|---:|---:|---:|---:|
| swift 1 | 1.833722 | 2.854032 | 1.556415 | 18800020992 | 18324547584 | 0.974709 |
| jinja 2 | 1.836421 | 2.864324 | 1.559732 | 18800020992 | 18324547584 | 0.974709 |

耗时比与峰值比分别满足 3 倍和 2 倍上限。FlashAttention 命中 26264 次，无缺失，后端零回退。扩展摘要未变。范围仅限 L2 输入和私有依赖修复，不增加默认配置或整项验收计数。

[L1](f-astra2-minicpmo-image-20261219.md) · [L2](f-astra2-minicpmo-image-l2-20261220.md) · [JSON](f-astra2-minicpmo-image-l4-20261221.json)
