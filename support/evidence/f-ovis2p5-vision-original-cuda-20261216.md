# F 组 Ovis2.5 原视觉单测

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，官方节点 `tests/test_align/test_template/test_vision.py::test_ovis2_5`。原媒体 `cat.png` SHA-256 为 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`；固定模型 revision `393c932b2a03e28eb9aaa503e3c4ab3ad384d958`。原提示和断言未改。

| 阶段 | 官方原例结果 | 实际资源 |
|---|---|---|
| 独立 PyTorch 原生 L1 | Step `270066.0`，cscg-qh06，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU0，峰值分配 5,541,783,040 B |
| Jittor L2 | Step `270344.0`，cscg-qh06，Slurm COMPLETED 0:0，JUnit 1 passed，MaxRSS 16,062,944 KiB | 1 张 RTX 4090，物理 GPU0，峰值分配 5,458,369,536 B |

原测试只执行视觉推理与打印输出，没有训练或明确性能阈值，L3/L4 不适用。两侧原始 JUnit、运行时设备收据和日志保存在 F 组工作器；Jittor 运行时 `torch` 为任务私有 shim。此验收仅覆盖上述固定源码、媒体、模型和记录的运行时。

[English](f-ovis2p5-vision-original-cuda-20261216.en.md)
