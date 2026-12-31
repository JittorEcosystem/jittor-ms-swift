# DeepSeek-OCR-2 独立配置验收

`tests/test_align/test_template/test_vision.py::test_deepseek_ocr_2` · [d6f28ba8c](https://github.com/King-Wood-Shen/jittor/commit/d6f28ba8cb871580f49ffb22760ae7325398a343) · [JSON](f-astra3-deepseek-ocr-2-profile-20261218.json)

原生 276101.0 与 Jittor 276486.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.46.3。Jittor 采样显存峰值为 8,918 MiB，回退 0 次。

两端均使用 FlashAttention 2、官方 ocr.png 和 256 个新 token 的上限，识别结果逐字匹配官方完整中文段落。276205.0 在视觉相对位置编码中缺少三维输入的一维线性插值支持，276283.0 在拼接 CPU 位置标记时分配了 CUDA 临时张量。修复分别复用单行双线性缩放及按输入设备分配的拼接路径。276344.0 和 276403.0 在视觉前向及扩展编译中超时。276486.0 复用缓存后用例耗时 330.29 秒。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

OCR 全文 415 字符。跨端所记录回复相同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
