# CUDA L1 · 327207.0

[tests/test_align/test_template/test_vision.py::test_ovis1_6](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py#L420)

[Native 318115.0](ovis16-gemma-318115.json) on qh10 and [Jittor 327207.0](ovis16-gemma-327207.json) on qh04 each passed one official pytest on a single RTX 4090. Both used Transformers 4.51.3, AIDC-AI/Ovis1.6-Gemma2-9B, the same five weight shards and the original image. Jittor 2.0.2 loaded 10,206,910,518 BF16 parameters on cuda:0 and recorded zero fallbacks before and after execution.

Runtime adapters handled GenerationMixin dispatch for the remote model, dense layout and split arguments. The head shared the embedding weight. For FP32 inputs it projected 12,800 vocabulary rows at a time and concatenated all 256,000 rows in order. This path ran 116 times. Acceptance covers this configuration only.

The original assertion compares Swift and Jinja replies. Both turns had identical replies and generated IDs across templates within each backend. All four input ID sequences matched across backends, as did all 14 generated tokens in the first turn. Both image replies described a grey and white kitten with large eyes and upright ears. Native generated 49 tokens and Jittor generated 44. Credit covers L1 template functionality only. Numerical parity and performance remain unverified.
