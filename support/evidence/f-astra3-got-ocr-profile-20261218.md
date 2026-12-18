# GOT-OCR HF 修复配置补充记录

`tests/test_align/test_template/test_vision.py::test_got_ocr_hf` · [e11e70293](https://github.com/King-Wood-Shen/jittor/commit/e11e702936553af9fe8a2b992e0e6b6ad942538f) · [JSON](f-astra3-got-ocr-profile-20261218.json)

复用原生 248066.0。275702.0 和 275719.0 在三维相对位置张量插值时报错。修复通过添加高度为 1 的维度执行线性插值。275774.0 使用 Transformers 4.56.2，校验 8 个模型文件与原图，保留 128 token 生成配置和原始前 200 字符断言。JUnit 通过 1 项，跳过 0 项。qh04 单张 RTX 4090 采样峰值 3728 MiB，回退 0 次。

本次在原始前向上采集视觉张量及 128 步 logits。对照 254981.0，图像分块前 973 个元素、首个视觉块输出 133242 个元素超出容差（rtol 和 atol 均为 0.01）。两侧处理器版本不同。全模型 L2 未通过。沿用 [D 组 L1](d-got-ocr-hf-original-cuda-20261213.md)，不重复计数。
