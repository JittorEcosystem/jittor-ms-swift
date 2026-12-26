# Qwen/Qwen3Guard-Gen-0.6B · CUDA L2

`tests/test_align/test_template/test_llm.py::test_qwen3_guard` · `ff512877` · [L1](a-guard-reviewed-20261217.md) · [JSON](qwen3guard-complete-l2-307370.json)

- 307140.0 · cscg-qh04 · 1 × RTX 4090 · 00:00:17 · 0:0
- 307370.0 · cscg-qh04 · 1 × RTX 4090 · 00:00:17 · 0:0

两种模板沿用原提示、种子 42、温度 0 和 128 个生成词元上限。310 个参数及 RoPE 缓冲区均一致。输入和生成词元编号、回复及 18 × 151,936 个分数逐值一致。两端都通过原回复相等断言。该配置的 Jittor 记录了 504 次 FlashAttention 调用，后端回退为零。

原作业 307140 的候选步骤超时，保留已完成的原生步骤。首次补测 307333.0 的分数完全一致，但频率缓冲区和物理卡编号检查失败。修复配置采用独立 SLEEF 3.8 的 FP32 幂函数，从模型配置独立初始化 Qwen3 默认旋转频率。L2 在不同分配的同型号显卡上比较，不主张同卡性能或默认安装通过。原例无训练或性能断言。
