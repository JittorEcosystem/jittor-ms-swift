# F 组 DeepSeek-VL / Janus 原视觉单测

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，官方节点 `tests/test_align/test_template/test_vision.py::test_deepseek_vl`。原测试文件 SHA-256 为 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`；原图像、128-token 配置和断言保持不变。

| 阶段 | 原例结果 | 实际资源 | 范围 |
|---|---|---|---|
| 独立 PyTorch 原生 L1 | Step `251135.0`，cscg-qh10，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU6，峰值分配 4,373,190,656 B | 原生参考，已计 L1，不重复增加 |
| Jittor L2 | Step `251364.0`，cscg-qh06，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU1，峰值分配 4,489,669,120 B | 原断言通过；私有 PIL 双三次缩放兼容修复，原图像输出与原生逐字节相同 |

两侧原始 JUnit、运行设备回执、日志及八份模型文件 SHA 校验留在 F 组工作器。既有 [L1 公开证据](f-vision-cuda-20261209.md) 保留；本次仅新增该节点的 L2 与完整验收，不重复计 L1。原例没有训练或性能阈值，L3/L4 不适用。私有兼容运行时不是默认安装的认证。

[English](f-janus-deepseek-vl-original-cuda-20261213.en.md)
