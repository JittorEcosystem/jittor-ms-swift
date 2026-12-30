# Qwen/Qwen3Guard-Gen-0.6B · CUDA L2

`tests/test_align/test_template/test_llm.py::test_qwen3_guard` · `ff512877` · [L1](a-guard-reviewed-20261217.en.md) · [JSON](qwen3guard-complete-l2-307370.json)

- 307140.0 · cscg-qh04 · 1 × RTX 4090 · 00:00:17 · 0:0
- 307370.0 · cscg-qh04 · 1 × RTX 4090 · 00:00:17 · 0:0

The two template paths used the original prompt, seed 42, temperature 0 and 128-token limit. All 310 parameters and the RoPE buffer matched. Input and generated token IDs, replies and all 18 × 151,936 scores matched exactly. Both original reply equality assertions passed. The configured Jittor runtime recorded 504 FlashAttention calls and zero fallbacks.

The original paired job 307140 timed out on its candidate step. The completed native step was reused. The first retry 307333.0 matched all scores but the comparison failed on the frequency buffer and physical device identity. The repaired candidate uses standalone SLEEF 3.8 FP32 powers for Qwen3 default rotary frequency initialization. It derives frequencies from the model configuration independently. L2 compares the same GPU model across allocations. No same-card performance or default installation result is claimed. The example has no training or speed assertion.
