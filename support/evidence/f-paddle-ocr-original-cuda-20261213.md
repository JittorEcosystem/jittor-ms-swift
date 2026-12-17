# F 组 PaddleOCR-VL 原 OCR 单测

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，官方节点 `tests/test_align/test_template/test_vision.py::test_paddle_ocr`。原测试文件 SHA-256 为 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`。原图 `ocr.png` 的 SHA-256 为 `a97f145cb72209768efafc67d894531f7494d91a34752b9c2856f191085b8a69`；原 1024-token 配置与完整 OCR 文本断言未改。

| 阶段 | 原例结果 | 实际资源 |
|---|---|---|
| 独立 PyTorch 原生 L1 | Step `254477.0`，cscg-qh10，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU3，峰值分配 2,181,094,912 B |
| Jittor L2 | Step `254486.0`，cscg-qh10，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU3，峰值分配 2,178,837,504 B |

两侧原始 JUnit、设备回执、日志、媒体 SHA 和资产核验留在 F 组工作器。此节点此前未计入公开 L1/L2 或完整验收；本次按 node ID 各计一次。原例没有训练、优化器或性能阈值，L3/L4 不适用。该结果只覆盖固定源码、资产、输入和记录的私有运行时，不证明默认安装。

[English](f-paddle-ocr-original-cuda-20261213.en.md)
