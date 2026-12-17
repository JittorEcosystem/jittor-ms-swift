# F 组 Qwen2-VL 原视觉单测

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，官方节点 `tests/test_align/test_template/test_vision.py::test_qwen2_vl`。保留原模型、猫图、提示和 caption 断言。任务私有 Jittor patch Conv3d 使用与原生一致的 BF16 计算；原测试函数与断言未改。

| 阶段 | 原例结果 | 实际资源 |
|---|---|---|
| 独立 PyTorch 原生 L1 | Step `271426.0`，cscg-qh07，Slurm COMPLETED 0:0，原 JUnit 1 passed，MaxRSS 2,104,748 KiB | 分配 1 张 RTX 4090，物理 GPU6，峰值分配 5,817,078,272 B |
| Jittor L2 | Step `272723.0`，cscg-qh06，Slurm COMPLETED 0:0，原 JUnit 1 passed，MaxRSS 11,643,372 KiB | 分配 1 张 RTX 4090，物理 GPU7，峰值分配 5,307,652,608 B |

原例只涉及视觉推理，没有训练路径或明确性能阈值，L3/L4 不适用。原始 JUnit、`SLURM_JOB_GPUS`、显存峰值及 Slurm 收据保存在 F 组工作器 `evidence/qwen2vl-native-271426/`、`evidence/qwen2vl-jittor-patch-dtype-272723/`。该验收仅覆盖固定源码、原资产和所记运行环境；此前失败与只读诊断均不计官方通过。

[English](f-qwen2vl-vision-original-cuda-20261217.en.md)
