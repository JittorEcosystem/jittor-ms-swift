# Alibaba-AAIG/YuFeng-XGuard-Reason-0.6B · CUDA L2

`tests/test_align/test_template/test_llm.py::test_yufeng_xguard` · `ff512877` · [L1](a-guard-reviewed-20261217.en.md) · [JSON](yufeng-complete-l2-307423.json)

- 307229.0 · cscg-qh07 · 1 × RTX 4090 · 00:00:22 · 0:0
- 307423.0 · cscg-qh10 · 1 × RTX 4090 · 00:00:24 · 0:0

The two template paths used the original prompt, seed 42, temperature 0 and 128-token limit. All 310 parameters and the RoPE buffer matched. Input and generated token IDs, replies and all 222 × 151,936 scores matched exactly. Both original reply equality assertions passed. The configured Jittor runtime recorded 6216 FlashAttention calls and zero fallbacks.

The original paired job 307229 timed out on its candidate step. The completed native step was reused. The first retry 307340.0 matched all scores but the comparison failed on the frequency buffer and physical device identity. The repaired candidate uses standalone SLEEF 3.8 FP32 powers for Qwen3 default rotary frequency initialization. It derives frequencies from the model configuration independently. L2 compares the same GPU model across allocations. No same-card performance or default installation result is claimed. The example has no training or speed assertion.
