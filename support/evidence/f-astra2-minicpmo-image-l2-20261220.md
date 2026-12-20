# MiniCPM-o 2.6 · 限定配置 CUDA L2

`tests/test_align/test_template/test_vision.py::test_minicpmo` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

ModelScope `e6da914adef31de63b70309b86d851c222640efa` · Transformers 4.51.3

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.13.0+cu130 · 280710.0 | cscg-qh04 · 1 × RTX 4090 | 18.906 | `bc147f299beefb333c2749441e344c290506a745081c53e31c0d68254b98402b` |
| [Jittor](https://github.com/King-Wood-Shen/jittor/commit/8c6f3d71f9f818532ee0aa8b453d0acd9e20e790) · 281028.0 | cscg-qh04 · 1 × RTX 4090 | 37.138 | `5b02a43b49ccc38657b98373952e9f2e4460e0964f56bc19522bda1e47f0585c` |

两端分别校验相同的 41 个模型文件。Swift 和 Jinja 均按原顺序读取 cat.png 和 animal.png，输入 722 个位置，生成 67 个 token，原始固定文本断言通过。跨端输入 ID、嵌入摘要、生成 token 和回复相同。134 个末位 BF16 词表向量转为 FP32 后逐值一致，20,327,800 个值全部有限，按原绝对和相对容差各 0.01 核验，超差数为零。

280665.0 因文件缺失在推理前结束。280718 在 Step 前退出。280736.0 通过回复断言，但嵌入和预测分数有差异，父作业未通过扩展完整性检查。280948.0 和 280965.0 将首差定位到视觉编码器后的重采样器。281009.0 使用 Welford 归约对齐宽度 3,584 的 BF16 LayerNorm。281011.0 验证了非连续 BF16 输入先舍入矩阵乘结果再加偏置的影响。281015.0 在两处修复后核对重采样器的 24 个摘要，全部相同。

候选保留私有 Transformers 子类检查、cuBLAS 12.4.5.8 和 cuDNN 9.19。两份 FlashAttention 扩展及 17 份编译记录的哈希前后不变。注意力命中 3,752 次，无缺失，后端零回退。本次仅覆盖双图请求的预测分数，固定版完整验收和性能状态不变。

[JSON](f-astra2-minicpmo-image-l2-20261220.json) · [L1](f-astra2-minicpmo-image-20261219.md)
