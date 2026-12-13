# F 组 Qwen2.5-Omni 原音频单测

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，官方节点 `tests/test_align/test_template/test_audio.py::test_qwen2_5_omni`，原音频和 128-token 生成配置、`response == response2` 断言保持不变。

| 阶段 | 原例结果 | 实际资源 | 边界 |
|---|---|---|---|
| 独立 PyTorch 原生 L1 | Step `260902.0`，JUnit 1 passed | 1 张 RTX 4090，峰值分配 22,422,848,000 B | 隔离安装真实 `qwen-omni-utils` 0.0.9；不计 Jittor 通过 |
| Jittor L2 | Step `261041.0`，Slurm COMPLETED 0:0，JUnit 1 passed | 1 张 RTX 4090，峰值分配 22,416,923,136 B | 私有运行入口仅把音频池化结果的原地 `transpose_` 改为非原地 `transpose`；不改官方断言 |

两次原音频获取的 SHA256 相同；完整 JUnit、实际设备与原始日志保存在组内工作器，未复制到公开仓库。此前 Jittor `260927.0` 在权重装载后因池化输出转置形状导致 `ln_post` 首错，保留为失败。原用例无训练状态或性能要求，L3、L4 不适用。本记录只覆盖该源码、资产、输入和私有运行时；不证明默认安装或其他 Omni 用例。

[English](f-omni-audio-original-cuda-20261213.en.md)
