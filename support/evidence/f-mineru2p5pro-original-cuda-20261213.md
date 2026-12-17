# F 组 MinerU2.5 Pro 原视觉单测

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，官方节点 `tests/test_align/test_template/test_vision.py::test_mineru2_5_pro`。原图 `ocr.png` SHA-256 为 `a97f145cb72209768efafc67d894531f7494d91a34752b9c2856f191085b8a69`。原模型 `OpenDataLab/MinerU2.5-Pro-2604-1.2B`、输入和测试断言未改。

| 阶段 | 原例结果 | 实际资源 |
|---|---|---|
| 独立 PyTorch 原生 L1 | Step `254376.0`，cscg-qh13，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU4，峰值分配 2,694,098,944 B |
| Jittor L2 | Step `254381.0`，cscg-qh06，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU6，峰值分配 3,583,087,616 B |

两侧原始 JUnit、设备回执和日志保存在 F 组工作器。公开库存此前已计入此节点的 L1 和完整节点，本次仅补充 L2，不重复增加 L1 或完整节点。原测试只执行图像推理与打印输出，没有训练路径或性能阈值，L3/L4 不适用。验收仅覆盖固定源码、原图、模型和所记录私有运行时。

[English](f-mineru2p5pro-original-cuda-20261213.en.md)
