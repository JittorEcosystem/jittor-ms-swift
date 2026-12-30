# mistralai/Ministral-3-8B-Instruct-2512-BF16 · CUDA L2

`tests/test_align/test_template/test_vision.py::test_mistral_2512` · `ff512877` · [L2](b-astra2-ministral-instruct-l2-20261223.md) · [L4](b-astra2-ministral-instruct-l4-20261223.md) · [JSON](mistral-2512-state-310537.json)

- 310452.0 · cscg-qh04 · 1 × RTX 4090 · 00:01:01 · 0:0
- 310537.0 · cscg-qh04 · 1 × RTX 4090 · 00:02:41 · 0:0

Transformers (native / candidate) · 5.7.0 / 5.7.0

仅补测模型加载。两端 535 个参数与缓冲区条目的类型、形状和转为 FP32 后的摘要一致。复核 280659.0 / 292558.0 的 JUnit 和输入、回复、词元与分数摘要，沿用已发布的 16,777,216 个分数比较结果及同卡性能记录。结论限于所列配置。

隔离候选端以 SLEEF 3.8 的 FP32 幂函数计算文本旋转频率。CUDA 上修复前后 1487 个位置的正弦与余弦共 380,672 个 BF16 值逐项一致，后端零回退。

沿用历史 YaRN 插值顺序和分词器配置，保留原分词器正则警告。文本旋转频率和原始频率副本均与原生一致。

310452.1 后仅这两个缓冲区在索引 37 存在差异。
