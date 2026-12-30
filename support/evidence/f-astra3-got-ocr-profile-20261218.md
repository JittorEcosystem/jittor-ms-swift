# GOT-OCR HF 修复配置补充记录

`tests/test_align/test_template/test_vision.py::test_got_ocr_hf` · [e11e70293](https://github.com/King-Wood-Shen/jittor/commit/e11e702936553af9fe8a2b992e0e6b6ad942538f) · [JSON](f-astra3-got-ocr-profile-20261218.json)

复用原生 248066.0。275702.0 和 275719.0 在三维相对位置张量插值时报错。修复通过添加高度为 1 的维度执行线性插值。275774.0 使用 Transformers 4.56.2，校验 8 个模型文件与原图，保留 128 token 生成配置和原始前 200 字符断言。JUnit 通过 1 项，跳过 0 项。qh04 单张 RTX 4090 采样峰值 3728 MiB，回退 0 次。

本次在原始前向上采集视觉张量及 128 步 logits。对照 254981.0，图像分块前 973 个元素、首个视觉块输出 133242 个元素超出容差（rtol 和 atol 均为 0.01）。两侧处理器版本不同。全模型 L2 未通过。沿用 [D 组 L1](d-got-ocr-hf-original-cuda-20261213.md)，不重复计数。

[e06a804ad](https://github.com/King-Wood-Shen/jittor/commit/e06a804ad60bcccd259628efbe1d61558d44451d) · Transformers 5.13.0 处理器对照 275834.0 在 qh06 单张 RTX 4090 通过同一原断言。采样峰值 3752 MiB，回退 0 次。对照 254981.0，图像分块输入逐值一致，投影后 1 个元素超差。首层注意力输入全部在容差内，注意力输出和视觉块输出分别有 4760 和 105982 个元素超差。此对照不增加 L1 或 L2 计数。

### CUDA 13 逐层复核

原生 279410.0 与 Jittor 279411.0 各使用单张 RTX 4090。两端均使用 Transformers 5.13.0，校验了相同的 8 个模型文件和原图，通过官方前 200 字符断言。候选端回退 0 次。沿用既有 L1 计数。

关闭 channels_last_activations，启用 JITTOR_GOT_OCR_WELFORD=1，并在一维线性插值后恢复 BF16。279367.0 的两项插值回归检查通过。两端采集 145 份数组，第 0、1 层输出逐值相同。第 2 层有 546 个值不同，其中 3 项超过原容差，最大绝对差 0.0625。128 步最高分词元全部相同，logits 最大绝对差 0.875。全模型 L2 未通过。

[92db65d59](https://github.com/King-Wood-Shen/jittor/commit/92db65d5924dc93498675303fd0eda58b6449108) · [JSON](f-astra3-got-ocr-profile-20261218.json)

### GOT-OCR 全局注意力归约

279465.0 将首差定位到第 2 层的 softmax。保持原配置并启用 JITTOR_GOT_OCR_SOFTMAX=1，仅对推理时形状为 [12, 4096, 4096] 的 CUDA FP32 普通 softmax 使用有序归约。279675.0 复核 12 个头，转回 BF16 的概率、上下文和第 2 层输出差异分别从 1974、51 和 546 项降为零。

279738.0 复用 279410.0 的原生结果，原始前 200 字符断言通过，回退为零。各步均用一张 RTX 4090。12 个视觉层输出逐值一致。128 步最高分词元全部一致，126 步的 logits 超出原容差，最大绝对差 0.453125。全模型 L2 仍未通过。

[9a30e0d56](https://github.com/King-Wood-Shen/jittor/commit/9a30e0d568dca81e8244f9e9657c1244ddff9773) · [JSON](f-astra3-got-ocr-profile-20261218.json)
