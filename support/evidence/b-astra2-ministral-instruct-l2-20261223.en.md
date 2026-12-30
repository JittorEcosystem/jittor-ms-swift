# mistralai/Ministral-3-8B-Instruct-2512-BF16 · Configured CUDA L2

`tests/test_align/test_template/test_vision.py::test_mistral_2512` · `ff512877`

PyTorch 2.13.0+cu130 `280659.0` → Jittor `292558.0` · cscg-qh06 → cscg-qh04 · RTX 4090 × 1 · Transformers 5.7.0

Both steps passed the upstream assertions, with one JUnit test each and no skips. The candidate recorded zero backend fallbacks. Both sides used the same 18 model files and cat image. For Swift, the input fingerprints, replies and all 128 generated token IDs per template matched. All 16,777,216 finite scores matched exactly across the full vocabulary of 131,072 entries. Absolute and relative tolerances were 0.01.

The candidate used FP32 patch convolution, CUTLASS vision attention, separate YaRN products and grouped FlashAttention decoding. Single-row RMSNorm used 512 threads with four adjacent values per lane for width 4096. This result covers the recorded configuration only. The paired L4 results are linked below. The candidate fixed the template date to 2026-12-20 to reproduce the native input.

Two of 148 prefill checkpoints differed. The maximum absolute difference in the rotary inverse frequencies was 1.82 × 10⁻¹². Stored BF16 sine and cosine values matched over all 1,486 positions. The L2 comparison covers the generated scores and replies.

[JSON](b-astra2-ministral-instruct-l2-20261223.json)

[Same-GPU L4 measurements](b-astra2-ministral-instruct-l4-20261223.en.md)
