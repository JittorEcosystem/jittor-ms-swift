# Ovis1.6-Llama3.2-3B 独立配置验收

`tests/test_align/test_template/test_vision.py::test_ovis1_6_llama3` · [71d28bffd](https://github.com/King-Wood-Shen/jittor/commit/71d28bffd586870535fecd3cbac2b31726169cd6) · [JSON](f-astra3-ovis16-siglip-profile-20261219.json)

原生 278205.0 与 Jittor 278902.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.46.3。Jittor 采样显存峰值为 9,294 MiB，回退 0 次。

该配置使用 CUDA 13 和数学 SDPA。SigLIP 的 1,152 通道 BF16 层归一化沿用 Welford 归约，tanh 近似 GELU 使用 FP32 中间值并在输出时转回 BF16。278591.0 的首层 GELU 与原生逐值一致，36 个检查点中 35 个相同，涵盖全部 27 个视觉块。278672.0 核实词元头投影相同，归一化有 1,174 项差异，最终视觉词元有 1,245 项差异，最大绝对差约 7.63 × 10⁻⁶。保留原始模型文件、权重和断言。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

默认回复全文 70 字符，另运行 Jinja。跨端所记录回复相同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
