# InternVL3-9B · 限定配置 CUDA L2

`tests/test_align/test_template/test_vision.py::test_internvl3_9b` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

ModelScope `68add6218116b39337aeb33c303b964e44faf7f2` · Transformers 4.51.3

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.13.0+cu130 · 280646.0 | cscg-qh04 · 1 × RTX 4090 | 15.683 | `691ddd6bfd0f8a660e3d611f70f81bf43262c73cb79433f145a674a15d12bfe0` |
| [Jittor](https://github.com/King-Wood-Shen/jittor/commit/734cd2a452c0ffab935e2b542f0a3911881208ac) · 280842.0 | cscg-qh04 · 1 × RTX 4090 | 658.002 | `a61fe3a8e00a3fe5c0aec77c37299160bfa4338ec5e2248514ca4578882cd638` |

双端逐件核验相同的 25 个模型文件和原图 cat.png。Swift 和 Jinja 均先输入 51 个文本位置，再输入 1,355 个图文位置，分别生成 9、27 个 token，原始回复相等断言通过。跨端输入 ID、输入嵌入摘要、生成 token 和回复摘要相同。72 个末位词表向量共 9,226,224 个 FP32 有限值，逐值差异为零，原绝对和相对容差均为 0.01。

280626.0 和 280630.0 的采集器未命中实例绑定方法。280691.0 通过回复断言，预测分数超差。280711.0 通过模型参数 use_flash_attn=False 对齐原生 eager 注意力后，纯文本分数和图文输入嵌入一致，图文分数仍有差异。280784.0 和 280789.0 将旋转频率差异定位到标量幂的舍入。280835.0 在三个底数上核验无需梯度的 CUDA FP32 powf 修复，两端各通过三项回归。

候选保留私有 Transformers 子类检查、cuBLAS 12.4.5.8 和 cuDNN 9.19，Jittor 后端零回退。本次仅核验该配置的预测分数，固定版完整验收、性能和其他输入长度状态不变。

[JSON](b-astra2-internvl3-9b-l2-20261220.json) · [L1](b-astra2-internvl3-9b-20261219.md)
