# DeepSeek-OCR 独立配置验收

`tests/test_align/test_template/test_vision.py::test_deepseek_ocr` · [e11e70293](https://github.com/King-Wood-Shen/jittor/commit/e11e702936553af9fe8a2b992e0e6b6ad942538f) · [JSON](f-astra3-deepseek-ocr-profile-20261219.json)

原生 274299.0 与 Jittor 277991.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.46.3。Jittor 采样显存峰值为 8,964 MiB，回退 0 次。

保留原始图片、FlashAttention 2、256 词元生成上限和整段 OCR 文本相等断言。两端的模型快照 99e7e206 共 13 个文件逐一匹配。Jittor e11e70293 修正三维输入显式指定输出长度时的一维线性插值，先前的 8 项插值回归已通过。277981.0 验证 64 和 128 维 BF16 内核，随后使用已编译扩展完成原例。两端全文均与原文一致。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

原生和候选均在 qh04 使用单张 RTX 4090。两端运行前后 532 个 Swift 文件及原测试脚本均与 ff512877 一致。逐一回读原日志、JUnit 和官方回执，确认两端使用 BF16 及 FlashAttention 2，均命中原断言的全部 420 个字符。仅按上述配置验收一次。保留加载期间 position_ids 初始化提示。离线复核的位置表为 0 至 256，未采集 CUDA 位置表及全步模型分数。无 L2、训练或性能计入。
