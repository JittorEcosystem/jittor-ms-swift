# DeepSeek-OCR 独立配置验收

`tests/test_align/test_template/test_vision.py::test_deepseek_ocr` · [e11e70293](https://github.com/King-Wood-Shen/jittor/commit/e11e702936553af9fe8a2b992e0e6b6ad942538f) · [JSON](f-astra3-deepseek-ocr-profile-20261219.json)

原生 274299.0 与 Jittor 277991.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.46.3。Jittor 采样显存峰值为 8,964 MiB，回退 0 次。

保留原始图片、FlashAttention 2、256 词元生成上限和整段 OCR 文本相等断言。两端的模型快照 99e7e206 共 13 个文件逐一匹配。Jittor e11e70293 修正三维输入显式指定输出长度时的一维线性插值，先前的 8 项插值回归已通过。277981.0 验证 64 和 128 维 BF16 内核，随后使用已编译扩展完成原例。两端全文均与原文一致。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。
