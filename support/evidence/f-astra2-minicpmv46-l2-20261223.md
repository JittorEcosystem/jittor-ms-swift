# MiniCPM-V 4.6 图像描述 · 限定配置 CUDA L2

原生 281061.0（PyTorch 2.13.0+cu130，JUnit 19.350 秒）与候选 291034.0（Jittor，JUnit 41.367 秒）各在 qh04 使用一张 RTX 4090，均通过原始断言，无失败、错误或跳过。两端使用 Transformers 5.7.0 和同一组 8 个模型文件、同一张 COCO 图片及原始提示。

Swift 和 Jinja 各有 231 个输入位置。跨端输入 ID、预处理结果、回答和全部 128 个生成词元一致。每个模板比较 128 × 248,094 个有限分数，两套模板合计 63,512,064 个，全部逐值相同。最大绝对差为零，绝对和相对容差均为 0.01。

单行解码的 RMSNorm 宽度为 1024。290707.0 和 290708.0 在第 11 步复现相同输入和权重，输出仅索引 530 不同。候选改用 256 线程按四个元素一组累加，再执行块内归约。290826.0 的前 11 步与原生 290677.0 一致，随后用完整官方测试确认两套模板。

候选沿用隔离的 FP32 卷积、分块扫描、门控归一化和解码递推归约。分块调用 36 次，注意力命中 3,322 次，后端回退为零。结论仅覆盖本次图像请求和隔离配置，不覆盖默认安装或 L4 性能。

`tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [JSON](f-astra2-minicpmv46-l2-20261223.json) · [L1](f-astra2-minicpmv46-image-20261219.md)
