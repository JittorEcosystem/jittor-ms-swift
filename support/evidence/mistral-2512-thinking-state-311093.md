# mistralai/Ministral-3-8B-Reasoning-2512 · CUDA L2

`tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · `ff512877` · [L2](b-astra2-ministral-reasoning-l2-20261223.md) · [L4](b-astra2-ministral-reasoning-l4-20261223.md) · [JSON](mistral-2512-thinking-state-311093.json)

- 311093.0 · cscg-qh04 · 1 × RTX 4090 · 00:01:35 · 0:0
- 311093.1 · cscg-qh04 · 1 × RTX 4090 · 00:09:55 · 0:0

Transformers (native / candidate) · 5.7.0 / 5.7.0

仅补测模型加载。两端 535 个参数与缓冲区条目的类型、形状和转为 FP32 后的摘要一致。复核 281257.0 / 292547.0 的 JUnit 和输入、回复、词元与分数摘要，沿用已发布的 33,554,432 个分数比较结果及同卡性能记录。结论限于所列配置。

隔离候选端以 SLEEF 3.8 的 FP32 幂函数计算文本旋转频率。CUDA 上修复前后 1070 个位置的正弦与余弦共 273,920 个 BF16 值逐项一致，后端零回退。

沿用历史 YaRN 插值顺序和分词器配置，保留原分词器正则警告。文本旋转频率和原始频率副本均与原生一致。
