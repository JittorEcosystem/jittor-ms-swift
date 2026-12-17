# F 组 Qwen3-VL-4B 原视频单测

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，官方节点 `tests/test_align/test_template/test_video.py::test_qwen3_vl`。原视频 `baby.mp4` SHA-256 为 `fc6562a172eb9cb3c760a3c9992349c1faa2c793c112b7b9e50bd5cb17c2164d`。原模型 `Qwen/Qwen3-VL-4B-Instruct`、输入和三路 128-token 输出相等断言均未改。

| 阶段 | 原例结果 | 实际资源 |
|---|---|---|
| 独立 PyTorch 原生 L1 | Step `254226.0`，cscg-qh17，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU7，峰值分配 9,442,938,368 B |
| Jittor L2 | Step `254424.0`，cscg-qh10，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU0，峰值分配 9,754,956,288 B |

两侧原始 JUnit、设备回执和日志保存在 F 组工作器。公开库存此前未计入此 node ID 的 L1、L2 或完整节点，本次按 node ID 各计一次。原测试没有训练路径或显式性能阈值，L3/L4 不适用。验收仅覆盖固定源码、原视频、模型和所记录私有运行时。

[English](f-qwen3vl-video-original-cuda-20261213.en.md)
