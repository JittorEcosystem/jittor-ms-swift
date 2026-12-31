# Phi-4-multimodal-instruct 独立配置验收

`tests/test_align/test_template/test_vision.py::test_phi4_vision` · [e23d42623](https://github.com/King-Wood-Shen/jittor/commit/e23d4262375d2dced2e890a0e9f86bb59a0b93fc) · [JSON](f-astra3-phi4-vision-profile-20261219.json)

原生 276767.0 与 Jittor 278044.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.46.3。Jittor 采样显存峰值为 12,920 MiB，回退 0 次。

图像描述全文和音频转写“今天天气真好呀”均满足原始断言。独立配置补齐多头注意力和元设备初始化，修正 nonzero 内部索引拼接与掩码标量写入的设备选择。使用 BF16 FlashAttention 扩展，包含 72 维视觉注意力所需的 96 维内核。保留先前的设备冲突和冷编译超时日志，热缓存下官方用例耗时 47.23 秒。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

图片描述和音频转写全文均通过。跨端所记录回复相同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
