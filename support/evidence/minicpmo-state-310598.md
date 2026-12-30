# OpenBMB/MiniCPM-o-2_6 · CUDA L2

`tests/test_align/test_template/test_vision.py::test_minicpmo` · `ff512877` · [L2](f-astra2-minicpmo-image-l2-20261220.md) · [L4](f-astra2-minicpmo-image-l4-20261221.md) · [JSON](minicpmo-state-310598.json)

- 310598.0 · cscg-qh04 · 1 × RTX 4090 · 00:01:10 · 0:0
- 310598.1 · cscg-qh04 · 1 × RTX 4090 · 00:08:47 · 0:0

Transformers (native / candidate) · 4.51.3 / 4.51.3

仅补测模型加载。两端 1162 个参数与缓冲区条目的类型、形状和转为 FP32 后的摘要一致。复核 280710.0 / 281028.0 的 JUnit 和输入、回复、词元与分数摘要，沿用已发布的 20,327,800 个分数比较结果及同卡性能记录。结论限于所列配置。

隔离候选端以 SLEEF 3.8 的 FP32 幂函数计算文本旋转频率。CUDA 上修复前后 789 个位置的正弦与余弦共 201,984 个 BF16 值逐项一致，后端零回退。
