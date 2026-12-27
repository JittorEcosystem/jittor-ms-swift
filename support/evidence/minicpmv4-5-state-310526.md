# OpenBMB/MiniCPM-V-4_5 · CUDA L2

`tests/test_align/test_template/test_vision.py::test_minicpmv4_5` · `ff512877` · [L2](f-astra2-minicpmv45-l2-20261220.md) · [L4](f-astra2-minicpmv45-l4-20261221.md) · [JSON](minicpmv4-5-state-310526.json)

- 310445.0 · cscg-qh04 · 1 × RTX 4090 · 00:01:10 · 0:0
- 310526.0 · cscg-qh04 · 1 × RTX 4090 · 00:01:44 · 0:0

Transformers (native / candidate) · 4.56.2 / 4.51.3

仅补测模型加载。两端 852 个参数与缓冲区条目的类型、形状和转为 FP32 后的摘要一致。复核 281056.0 / 281347.0 的 JUnit 和输入、回复、词元与分数摘要，沿用已发布的 38,847,488 个分数比较结果及同卡性能记录。结论限于所列配置。

隔离候选端以 SLEEF 3.8 的 FP32 幂函数计算文本旋转频率。CUDA 上修复前后 348 个位置的正弦与余弦共 89,088 个 BF16 值逐项一致，后端零回退。

310445.1 之后的比较仅在 inv_freq[37] 出现差异。原生和候选 Transformers 版本分别沿用原 L2 配置。
