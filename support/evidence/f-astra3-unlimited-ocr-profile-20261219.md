# Unlimited-OCR 独立配置验收

`tests/test_align/test_template/test_vision.py::test_unlimited_ocr` · [e11e70293](https://github.com/King-Wood-Shen/jittor/commit/e11e702936553af9fe8a2b992e0e6b6ad942538f) · [JSON](f-astra3-unlimited-ocr-profile-20261219.json)

原生 275395.0 与 Jittor 278000.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.46.3。Jittor 采样显存峰值为 13,920 MiB，回退 0 次。

两端的模型文件逐一核对，共 16 个，使用同一原图和原始 256 词元上限。Jittor e11e70293 复用已经验证的 64 和 128 维 BF16 内核。原例仅打印回复，没有文本或坐标相等断言。两端均生成 256 个词元，均在末段坐标处截断。第 27 个词元起有差异，第二个标题框原生为 [97, 35, 186, 93]，Jittor 为 [97, 36, 184, 93]。仅记录原例运行通过。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。
