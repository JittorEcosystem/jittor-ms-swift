# F 组 LLaVA-OneVision-HF 原视觉单测

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，官方节点 `tests/test_align/test_template/test_vision.py::test_llava_onevision_hf`。原测试文件 SHA-256 为 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`；原输入、配置和断言未改。

| 阶段 | 原例结果 | 实际资源 | 范围 |
|---|---|---|---|
| 独立 PyTorch 原生 L1 | Step `248096.0`，cscg-qh07，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU0，峰值分配 2,132,748,800 B | 已计 L1，不重复增加 |
| Jittor L2 | Step `250872.0`，cscg-qh13，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU2，峰值分配 2,218,848,768 B | 原断言通过；原测试及辅助函数 AST 已核 |

两侧原始 JUnit、设备回执、日志和资产核验留在 F 组工作器。既有 [L1 公开证据](f-vision-cuda-20261209.md) 保留；本次仅新增该节点的 L2 与完整验收，不重复计 L1。原例无训练或性能阈值，L3/L4 不适用。结果只覆盖所记录的固定源码、资产、输入和私有运行时，不证明默认安装。

[English](f-llava-onevision-hf-original-cuda-20261213.en.md)
