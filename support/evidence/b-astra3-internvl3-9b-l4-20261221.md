# InternVL3-9B · 限定配置 CUDA L4

`tests/test_align/test_template/test_vision.py::test_internvl3_9b` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`

Step `285209.0` 在 cscg-qh04 同一张 RTX 4090 上依次启动独立的 PyTorch 2.13.0+cu130 和 Jittor 2.0.2 进程。两端核验了同一版本的 25 个模型文件和原图 cat.png。沿用 L2 的 Transformers 4.51.3、候选侧私有兼容配置和 `use_flash_attn=False`。两端均通过原始断言，候选端零回退。

每个模板调用原始 `_infer_model`，预热两次，再测五次。每次调用前后同步 CUDA，28 次回复摘要均与 L2 一致。

| 模板 | 原生中位秒数 | Jittor 中位秒数 | 耗时比 |
|---|---:|---:|---:|
| Swift | 1.881969 | 2.955194 | 1.570267 |
| Jinja | 1.870261 | 2.960520 | 1.582945 |

两个进程的框架分配峰值分别为 20,017,793,024 和 20,003,236,864 字节，峰值比为 0.999273。耗时比和峰值比均满足 3 倍和 2 倍上限。结果仅适用于上述配置和输入，固定版整项计数不变。

[L1](b-astra2-internvl3-9b-20261219.md) · [L2](b-astra2-internvl3-9b-l2-20261220.md) · [JSON](b-astra3-internvl3-9b-l4-20261221.json)
