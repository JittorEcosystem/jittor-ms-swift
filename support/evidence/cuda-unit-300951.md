# deepseek-ai/DeepSeek-OCR · CUDA L1 · 2026-12-24

[`tests/test_align/test_vllm_vlm.py::test_deepseek_ocr`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

适配层将连续张量转为字节视图，避免将 dtype 误解析为形状。

Step `300951.0` 使用单张 RTX 4090，退出码为 0。JUnit 记录用例通过 1 项，失败、错误、跳过均为 0。工作进程确认 3,336,106,240 个参数均为 cuda:0 上的 Jittor Var，父进程与工作进程均无回退。仅验证本配置可执行，数值对齐与性能尚未验收。

- Model revision `99e7e2063f5efd86e50e69c41d37f53b1438caad`
- Image SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`
- JUnit SHA256 `055020bc8a3d3f69a142057c5db76fe3847b43bcd9714b587b2914d3d9be7d5d`
- Receipt SHA256 `2d95e315bb75476742cd3390d65db85b1bc0558efe53b41947ee8e5848767dfc`
- Worker evidence SHA256 `0af18c8689ce69beefd429c1d55ae63265b8c3bf66bc4ef29c27a655d35c6579`

## 2026-12-30 原生对照

Step `318831.0` 在 qh04 单张 RTX 4090 上通过，使用 PyTorch 2.13、vLLM 0.29.0 和 Transformers 5.13.0。两端使用上列同一模型版本和图片。官方用例只打印回复，未对内容设断言。原生生成达到 64 个词元上限。

Jittor 日志只保留了回复文本。关闭特殊词元后重新编码得到 64 个 ID。两端解码均可还原各自文本，原生文本重新编码也与实录的 64 个 ID 全等。前 20 个 ID 一致，第 21 个原生 ID 为 7539，Jittor 文本重编码为 94995。由此可确认回复不同，尚不能定位最早发生差异的 logits。保留 L1。

- Tokenizer SHA256 `a02f8fd5228c90256bb4f6554c34a579d48f909e5beb232dc4afad870b55a8b4`
- Native JUnit SHA256 `92e640c93de71797054a3a838ee95fe5588a7d6aae6563e79dedeef4c61f7374`
- Native receipt SHA256 `e510ff046f6d67153cb9883062317de54b8d5794dfdd0a3c79d1143f42a994cf`
- Native worker evidence SHA256 `c576de76c62eeab86e68b12a533410ce4c39a0b659d045394c01643aa253d32c`
- Native generation trace SHA256 `f492e1a604cc2701a62e06ec706d5584b846790d5e961cfd2953f39760e632e0`

## CUDA v2 限定配置

原例对猫图执行描述并打印，两端都描述了蓝眼幼猫，后续措辞不同。未测试文档识别质量。[双端回执](deepseek-vllm-pairs-318896.json)核实单卡设备、模型版本、同一原图和候选零回退。只计原用例一次，复用 L1。未计模型 L2、训练或性能。
