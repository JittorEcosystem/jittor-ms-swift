# 显式 benchmark=False 的原 pixels 视觉阶段

`262800.0` 单 RTX4090 将原五 tile pixels 通过完整 vision24＋原 final LayerNorm，两次输出均逐字节 Native，含 signed zero。必须显式公共 benchmark=False（底层 -1→0）；旧默认策略失败保留，默认策略未修。无 projector／语言／生成，不授官方整模型 L2，不改等级／完整计数、默认安装或 core pins。见[条件、原值与失败边界](../support/evidence/b-hf-pixels-vision24-benchmark0-stage-20261214.md)。
