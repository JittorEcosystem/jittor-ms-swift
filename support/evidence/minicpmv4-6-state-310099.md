# OpenBMB/MiniCPM-V-4.6 · CUDA L2

`tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · `ff512877` · [L2](f-astra2-minicpmv46-l2-20261223.md) · [L4](f-astra2-minicpmv46-l4-20261223.md) · [JSON](minicpmv4-6-state-310099.json)

- 310099.0 · cscg-qh04 · 1 × RTX 4090 · 00:00:36 · 0:0
- 310099.1 · cscg-qh04 · 1 × RTX 4090 · 00:08:14 · 0:0

Transformers (native / candidate) · 5.7.0 / 5.7.0

仅补测模型加载。两端 781 个参数与缓冲区条目的类型、形状和转为 FP32 后的摘要一致。复核 281061.0 / 291034.0 的 JUnit 和输入、回复、词元与分数摘要，沿用已发布的 63,512,064 个分数比较结果及同卡性能记录。结论限于所列配置。
