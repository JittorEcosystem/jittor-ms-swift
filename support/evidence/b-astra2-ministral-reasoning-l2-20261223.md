# mistralai/Ministral-3-8B-Reasoning-2512 · 限定配置 CUDA L2

`tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · `ff512877`

PyTorch 2.13.0+cu130 `281257.0` → Jittor `292547.0` · qh04 · RTX 4090 × 1 · Transformers 5.7.0

两端各通过一条原始 JUnit 测试，无跳过，候选后端零回退。两端使用相同的 18 个模型文件和猫图。Swift 和 Jinja 的输入摘要、回答和每套模板的 128 个生成词元均一致。全词表宽度 131,072，共 33,554,432 个有限分数逐值相同，绝对和相对容差均为 0.01。

候选使用 FP32 图像分块卷积、CUTLASS 视觉注意力、分开计算的 YaRN 乘积和分组 FlashAttention 解码。宽度 4096 的单行 RMSNorm 使用 512 个线程，每个线程按四个相邻元素一组累加。结论限于本次配置，同卡 L4 结果见下方链接。

[JSON](b-astra2-ministral-reasoning-l2-20261223.json)

[同卡 L4 实测](b-astra2-ministral-reasoning-l4-20261223.md)
