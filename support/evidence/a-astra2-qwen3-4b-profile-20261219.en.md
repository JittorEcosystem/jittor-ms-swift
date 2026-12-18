# Qwen3-4B greedy generation with both templates

[中文](a-astra2-qwen3-4b-profile-20261219.md) · [Verification data](a-astra2-qwen3-4b-profile-20261219.json)

The repaired configuration passed L1 and L2 for [test_qwen3 at MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py#L47-L52). The test has no training or performance assertion, so L3 and L4 do not apply. Default installation counts remain unchanged. The prompt contains a literal `<image>` marker.

Both sides used the same single RTX 4090 on cscg-qh04 at different times, Transformers 4.56.2, BF16 and Qwen/Qwen3-4B revision `2c54d5a`. The Torch 2.11.0+cu130 reference from [257281.0](a-qwen3-greedy-reference-20261212.en.md) matched the unobserved outputs from 253416.0. The older job exited 21 when its candidate failed comparison. This review reused only its archived native results.

Step 278082.0 used Jittor `1a4528f8c` and FlashAttention `060c9188`. Both the control without forward hooks and the instrumented run passed the original Swift/Jinja response equality assertion with zero fallbacks. Both preserved the generation signature, verified that Swift supplied `use_model_defaults=False` and confirmed greedy decoding on all four requests. The earlier observer lost that argument, so this review excludes 257115.0 and 278047.0.

All three sets of generated sequences agreed, with 10, 67, 10 and 67 generated tokens. Actual inputs matched at all 154 prefixes. All 151,936 BF16 logits per step matched bit for bit. The original comparator also verified 399 parameters and one buffer. It retains the historical contract's source field. The installation path and extension hashes identify the current candidate.
