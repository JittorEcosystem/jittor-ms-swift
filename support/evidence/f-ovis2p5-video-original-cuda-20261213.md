# F 组 Ovis2.5 原视频单测

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，官方节点 `tests/test_align/test_template/test_video.py::test_ovis2_5`。原视频 `baby.mp4` SHA-256 为 `fc6562a172eb9cb3c760a3c9992349c1faa2c793c112b7b9e50bd5cb17c2164d`。原模型 `AIDC-AI/Ovis2.5-2B`、视频、提示和测试断言未改。

| 阶段 | 原例结果 | 实际资源 |
|---|---|---|
| 独立 PyTorch 原生 L1 | Step `254041.0`，cscg-qh17，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU7，峰值分配 6,348,067,328 B |
| Jittor L2 | Step `254419.0`，cscg-qh13，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU0，峰值分配 6,070,953,984 B |

两侧原始 JUnit、设备回执和日志保存在 F 组工作器。公开库存此前已计入此节点的 L1 和完整节点，本次仅补充 L2，不重复增加 L1 或完整节点。原测试只执行视频推理与打印输出，没有训练路径或性能阈值，L3/L4 不适用。验收仅覆盖固定源码、原视频、模型和所记录私有运行时。

[English](f-ovis2p5-video-original-cuda-20261213.en.md)
