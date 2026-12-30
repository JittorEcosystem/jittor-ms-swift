# InternVL3-9B · CUDA L2

`tests/test_align/test_template/test_vision.py::test_internvl3_9b` · `ff512877` · [L2](b-astra2-internvl3-9b-l2-20261220.en.md) · [L4](b-astra3-internvl3-9b-l4-20261221.en.md) · [JSON](internvl3-9b-state-315688.json)

ModelScope `68add6218116b39337aeb33c303b964e44faf7f2` · Transformers 4.51.3

- 315688.0 · cscg-qh04 · 1 × RTX 4090 · 00:01:12 · 0:0
- 315688.1 · cscg-qh04 · 1 × RTX 4090 · 00:08:23 · 0:0

The two load-only processes ran sequentially on the same GPU. Names and shapes for all 685 BF16 parameters matched the four-shard index on both sides. All 9,138,793,472 values were finite. Every per-tensor SHA-256 digest matched after conversion to FP32. Neither model exposed named buffers at load time.

We verified the original assertions, inputs, replies and 9,226,224 scores from 280646.0 and 280842.0 and reused the 28 replies and synchronized measurements from 285209.0. Training trajectories do not apply to this inference test. Acceptance covers only the recorded inputs and configuration. Jittor used the private Transformers compatibility profile, cuBLAS 12.4.5.8, cuDNN 9.19 and `use_flash_attn=False`, with `InternLM2Attention` for language, FlashAttention disabled for vision and zero backend fallbacks.
