# mistralai/Ministral-3-8B-Instruct-2512-BF16 · 限定配置 CUDA L2

`tests/test_align/test_template/test_vision.py::test_mistral_2512` · `ff512877`

PyTorch 2.13.0+cu130 `280659.0` → Jittor `292558.0` · cscg-qh06 → cscg-qh04 · RTX 4090 × 1 · Transformers 5.7.0

两端各通过一条原始 JUnit 测试，无跳过，候选后端零回退。两端使用相同的 18 个模型文件和猫图。Swift 模板的输入摘要、回答和 128 个生成词元均一致。全词表宽度 131,072，共 16,777,216 个有限分数逐值相同，绝对和相对容差均为 0.01。

候选使用 FP32 图像分块卷积、CUTLASS 视觉注意力、分开计算的 YaRN 乘积和分组 FlashAttention 解码。宽度 4096 的单行 RMSNorm 使用 512 个线程，每个线程按四个相邻元素一组累加。结论限于本次配置，同卡 L4 结果见下方链接。候选将模板日期固定为 2026-12-20，复现原生输入。

预填充阶段的 148 个检查点中，两个旋转位置编码逆频率缓冲区存在差异，最大绝对差为 1.82 × 10⁻¹²。全部 1,486 个位置的 BF16 正弦和余弦值一致。本次 L2 对比覆盖生成分数和回答。

[JSON](b-astra2-ministral-instruct-l2-20261223.json)

[同卡 L4 实测](b-astra2-ministral-instruct-l4-20261223.md)
