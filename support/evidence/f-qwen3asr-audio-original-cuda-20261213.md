# F 组 Qwen3-ASR 原音频单测

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，官方节点 `tests/test_align/test_template/test_audio.py::test_qwen3_asr`。原 128-token 音频生成与断言 `response == 'language Chinese<asr_text>甚至出现交易几乎停滞的情况。'` 保持不变；原音频 SHA256 为 `46dbc998c9d1d48111267c40741dd3200f2e5bcf4075f8c4c97f4451160dce50`。

| 阶段 | 原例结果 | 实际资源 | 边界 |
|---|---|---|---|
| 独立 PyTorch 原生 L1 | 数字 Step `255087.0`，Slurm COMPLETED，JUnit 1 passed | `cscg-qh13`，1 张 RTX 4090，物理 GPU7，峰值分配 4,698,449,408 B | 原生参考单独计；不计 Jittor 通过 |
| Jittor L2 | 数字 Step `255134.0`，Slurm COMPLETED，JUnit 1 passed | `cscg-qh13`，1 张 RTX 4090，物理 GPU7，峰值分配 4,129,480,704 B | 私有兼容层修复布尔音频 padding；原断言未改 |

测试源码 SHA256 为 `7810f0e32c18374c035e71a372f7452434a67e7c730af072a56cedd637067f21`；Jittor 实际兼容层 `nn/rnn.py` SHA256 为 `65892fe0d0301f07019e636dfb0bdfc90e086ea80b67ac7014bdd559d8ab2f14`。完整 JUnit、实际设备和运行日志保存在 F 组工作器。此前失败作业保留，不作为通过。原用例没有训练或性能断言，L3、L4 不适用。本记录只证明该固定源码、音频、模型资产和私有运行时，不证明默认安装或其他 ASR 用例。

[English](f-qwen3asr-audio-original-cuda-20261213.en.md)
