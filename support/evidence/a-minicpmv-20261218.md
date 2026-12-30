# MiniCPM-V 2.6 视频推理 · CUDA L1 / L2

`tests/test_align/test_template/test_video.py::test_minicpmv` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `95ce44fb6829114965e3a8f5c15865bcc2726d5d65c2a50a206369b57d5d6067`

`OpenBMB/MiniCPM-V-2_6` · ModelScope `9b7bcc077654ab782886360916e29b3d6b38c885` · Transformers 4.56.2 · `baby.mp4` SHA-256 `fc6562a172eb9cb3c760a3c9992349c1faa2c793c112b7b9e50bd5cb17c2164d`

| 框架 | Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---|---:|---|
| PyTorch 2.13.0+cu130 | 275687.0 | cscg-qh04 · 1 × RTX 4090 | 18.040 | `07c68f3d4c680ee7c8042f558672925a135ce80678a59e4a6d90e2fe7c25c9cf` |
| Jittor 2.0.2 | 276207.0 | cscg-qh06 · 1 × RTX 4090 | 728.222 | `b6fa2e803ade71db130b4b2f061f76c772ca9ce97ff0f8906f88680aae9a357b` |

两端各通过一项，无失败、错误或跳过。默认模板与 Jinja 模板各用同一引擎先问候再描述视频，原例保留种子 42、温度 0 和 128 token 上限。每端读取两次通过摘要校验的视频。候选 532 份 Swift 源文件运行前后摘要一致，回退计数为零，出现一条图像处理器参数弃用警告。

原例未断言文本相等。日志中两种模板的描述在各自引擎内相同，跨框架存在差异。下表为视频回复的字符数和 UTF-8 摘要。

| 框架 | 字符 | SHA-256 |
|---|---:|---|
| PyTorch | 169 | `d6a1ef0334547f519c5e6fdeb62aa53c896e2976854ff38e4664467556e6c31d` |
| Jittor | 142 | `7dca8bc3f72a1340d5ead097d2a5e0dd3407fcc8653771e714f8ba7d5dd0d1d4` |

[Jittor `cca0a1e01ead3c384c2665a2a8540115066b0f70`](https://github.com/King-Wood-Shen/jittor/commit/cca0a1e01ead3c384c2665a2a8540115066b0f70) · official.json SHA-256 `ddff4bee6f6668421d609ddd7de3066514fac9bb1a89965931b7cc911745b8c9`

## 原视频限定配置 CUDA L2

PyTorch 2.13.0+cu130 (Transformers 4.51.3) / Jittor 2.0.2 (Transformers 4.51.3)

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| 281455.0 | cscg-qh11 · 1 × RTX 4090 | 19.606 | `8f28306affddc56ec3e683f10bf47ece221382005f1d7ce6d359904e00ae1cd5` |
| 281823.0 | cscg-qh06 · 1 × RTX 4090 | 46.056 | `6aca4c6573cdefa5125f3f1d7342331e4b7461e12d4d1022070fe76e024ec9f7` |

两端核验同一批 25 个模型文件和 baby.mp4，保留种子 42、温度 0 和生成上限 128，原例均通过。每种模板的问候和视频两轮分别使用 20 和 710 个输入位置，生成 9 和 106 个词元。Swift 和 Jinja 的输入 ID、初始 BF16 嵌入、生成 ID 及回复均跨端一致。所有生成位置的 34883180 个 BF16 词表分数转为 FP32 后逐位一致。非有限值、零值位置差异和超过绝对及相对容差 0.01 的元素均为零。

独立目录重建的两份 FlashAttention 库共 11 个编译对象，已核对源码与编译参数。候选复用 [Jittor 3a9468f07](https://github.com/King-Wood-Shen/jittor/commit/3a9468f077911662105efcc468757c28ba9aca9a) 的部分模块，使用 cuDNN 9.19 和同步执行。矩阵乘法及张量工厂来自 [8f005d97d](https://github.com/King-Wood-Shen/jittor/commit/8f005d97d61d64b90f04c86711b95c96d04959ca)。设置 `JT_CUDA_PACK_BF16_BMM=1` 后，候选在批量推理中将转置后的 BF16 矩阵连续存放。2.6 重采样器使用自身的投影路径，仅在实际加载可选投影模块时核对其来源。两份库和 30 份构建记录在推理前后哈希不变，后端回退为零。仅覆盖所列配置，保留上文的旧版差异。本推理用例不涉及训练恢复，未评估性能。

- 281455.0 receipt SHA-256 `f9246ecc6e5a65ef560f8eb000a1b47cc45128292eac39785b035e7a795e09e2`
- 281823.0 receipt SHA-256 `d17ca84d7caca55b106651ac86ddb15607551a34792d86ec82a370352a3a15c9`
- L2 SHA-256 `fd1328bf957975ee3a746cd673737ab4bf6da9262dd01b2ecf333eee3f650788`
