# F 组 GOT-OCR2.0 原视觉单测

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，官方节点 `tests/test_align/test_template/test_vision.py::test_got_ocr`。原测试文件 SHA-256 为 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`；原图 `ocr.png` SHA-256 为 `a97f145cb72209768efafc67d894531f7494d91a34752b9c2856f191085b8a69`。原模型、输入与测试断言未改。

| 阶段 | 原例结果 | 实际资源 |
|---|---|---|
| 独立 PyTorch 原生 L1 | Step `248053.0`，cscg-qh13，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU6，峰值分配 2,420,256,768 B |
| Jittor L2 | Step `254682.0`，cscg-qh07，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU5，峰值分配 1,958,517,248 B |

两侧原始 JUnit、设备回执、日志和媒体核验留在 F 组工作器。该节点此前未列入公开 L1/L2 或完整验收库存，本次按 node ID 各计一次。原测试没有训练路径或性能阈值，L3/L4 不适用。结果只覆盖固定源码、资产、输入和记录的私有运行时，不证明默认安装。

[English](f-got-ocr2p0-original-cuda-20261213.en.md)
