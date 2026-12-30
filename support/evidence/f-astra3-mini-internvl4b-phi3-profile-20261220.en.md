# Mini-InternVL 4B Phi-3 · L2

`tests/test_align/test_template/test_vision.py::test_internvl2_phi3`

The separate eager profile passed the original test. Default and Jinja each completed text and image generation. The four calls produced 21, 104, 21 and 128 tokens. The source has no expected string assertion. Input IDs, generated IDs and all 274 FP32 score arrays of shape [1, 32020] matched exactly.

The archived native capture and unobserved control both passed within 269091.0. That step failed overall because the old candidate observer changed generation. Only the verified native phases serve as references. In 279445.0, the new observer retained tensor references and read values after sampling. Control 279549.0 collected no scores, reproduced all four calls and matched the FP32 hashes of all 541 parameters covering 4,146,855,936 values.

Each step used one RTX 4090. Both new runs saw a single unchanged UUID under both visibility checks. Their cumulative fallback counts ended at zero, implying zero at entry. This result leaves the fixed baseline unchanged.

`CUDA 13, BF16, Phi3Attention eager, vision flash disabled`

[ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [8f5eb88d2](https://github.com/King-Wood-Shen/jittor/commit/8f5eb88d2c51c84e08aeb154c9071403cadaa96b) · [JSON](f-astra3-mini-internvl4b-phi3-profile-20261220.json) · [L1](b-mini4b-phi3-original-l1-20261210.en.md)
