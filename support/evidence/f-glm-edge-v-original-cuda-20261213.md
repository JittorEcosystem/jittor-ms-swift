# F 组 GLM-edge-v 原视觉单测

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，官方节点 `tests/test_align/test_template/test_vision.py::test_glm_edge_v`。原测试文件 SHA-256 为 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`；原图 `cat.png` SHA-256 为 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`。原模型、输入与断言未改。

| 阶段 | 原例结果 | 实际资源 |
|---|---|---|
| 独立 PyTorch 原生 L1 | Step `254578.0`，cscg-qh10，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU6，峰值分配 4,274,077,696 B |
| Jittor L2 | Step `254700.0`，cscg-qh10，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，物理 GPU7，峰值分配 4,423,791,616 B |

两侧原始 JUnit、设备回执、日志和媒体核验留在 F 组工作器。运行时对固定 GLM-edge 权重、处理器及缓存接口做了与 Transformers 5.13 对应的私有兼容适配；本条只证明记录的环境与原例结果，不推断默认安装。该节点此前未列入公开 L1/L2 或完整验收库存，本次按 node ID 各计一次。原测试没有训练路径或性能阈值，L3/L4 不适用。

[English](f-glm-edge-v-original-cuda-20261213.en.md)
