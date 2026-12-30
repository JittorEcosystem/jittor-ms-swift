# InternVL3-9B · CUDA L2

`tests/test_align/test_template/test_vision.py::test_internvl3_9b` · `ff512877` · [L2](b-astra2-internvl3-9b-l2-20261220.md) · [L4](b-astra3-internvl3-9b-l4-20261221.md) · [JSON](internvl3-9b-state-315688.json)

ModelScope `68add6218116b39337aeb33c303b964e44faf7f2` · Transformers 4.51.3

- 315688.0 · cscg-qh04 · 1 × RTX 4090 · 00:01:12 · 0:0
- 315688.1 · cscg-qh04 · 1 × RTX 4090 · 00:08:23 · 0:0

本次只加载模型，未重复生成。两个进程先后使用同一张卡。四个分片的索引与两端全部 685 个 BF16 参数的名称和形状一致。9,138,793,472 个值均有限，逐张量转为 FP32 后的 SHA-256 全部相同。加载时两端均无具名缓冲区。

复核两端 280646.0 和 280842.0 的原始断言、输入、回复和 9,226,224 个分数，复用 285209.0 的 28 次回复及同步性能结果。此推理节点无需训练轨迹。完整验收仅适用于上述输入和记录配置。Jittor 使用私有 Transformers 兼容配置、cuBLAS 12.4.5.8、cuDNN 9.19 和 `use_flash_attn=False`，语言侧为 `InternLM2Attention`，视觉侧关闭 FlashAttention，后端零回退。
