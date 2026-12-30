# Alibaba-AAIG/YuFeng-XGuard-Reason-0.6B · CUDA L2

`tests/test_align/test_template/test_llm.py::test_yufeng_xguard` · `ff512877` · [L1](a-guard-reviewed-20261217.md) · [JSON](yufeng-complete-l2-307423.json)

- 307229.0 · cscg-qh07 · 1 × RTX 4090 · 00:00:22 · 0:0
- 307423.0 · cscg-qh10 · 1 × RTX 4090 · 00:00:24 · 0:0

两种模板沿用原提示、种子 42、温度 0 和 128 个生成词元上限。310 个参数及 RoPE 缓冲区均一致。输入和生成词元编号、回复及 222 × 151,936 个分数逐值一致。两端都通过原回复相等断言。该配置的 Jittor 记录了 6216 次 FlashAttention 调用，后端回退为零。

原作业 307229 的候选步骤超时，保留已完成的原生步骤。首次补测 307340.0 的分数完全一致，但频率缓冲区和物理卡编号检查失败。修复配置采用独立 SLEEF 3.8 的 FP32 幂函数，从模型配置独立初始化 Qwen3 默认旋转频率。L2 在不同分配的同型号显卡上比较，不主张同卡性能或默认安装通过。原例无训练或性能断言。
