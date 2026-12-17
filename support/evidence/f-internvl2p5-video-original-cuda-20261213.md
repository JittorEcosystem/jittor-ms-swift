# F 组 InternVL2.5-2B 原视频单测

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，官方节点 `tests/test_align/test_template/test_video.py::test_internvl2_5`。原视频 `baby.mp4` SHA-256 为 `fc6562a172eb9cb3c760a3c9992349c1faa2c793c112b7b9e50bd5cb17c2164d`。原模型 `OpenGVLab/InternVL2_5-2B`、两次模板调用与测试断言未改。

| 阶段 | 原例结果 | 实际资源 |
|---|---|---|
| 独立 PyTorch 原生 L1 | Step `254017.0`，cscg-qh17，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU4，峰值分配 6,978,696,704 B |
| Jittor L2 | Step `254204.0`，cscg-qh17，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU7，峰值分配 7,530,450,944 B |

两侧原始 JUnit、设备回执和日志保存在 F 组工作器。公开库存此前未计入此 node ID 的 L1、L2 或完整节点，本次按 node ID 各计一次。原测试两次调用 `_infer_model`，没有训练路径或显式性能阈值，L3/L4 不适用。验收仅覆盖固定源码、原视频、模型和所记录私有运行时。

[English](f-internvl2p5-video-original-cuda-20261213.en.md)
