# InternVL3-9B · Configured CUDA L2

`tests/test_align/test_template/test_vision.py::test_internvl3_9b` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

ModelScope `68add6218116b39337aeb33c303b964e44faf7f2` · Transformers 4.51.3

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.13.0+cu130 · 280646.0 | cscg-qh04 · 1 × RTX 4090 | 15.683 | `691ddd6bfd0f8a660e3d611f70f81bf43262c73cb79433f145a674a15d12bfe0` |
| [Jittor](https://github.com/King-Wood-Shen/jittor/commit/734cd2a452c0ffab935e2b542f0a3911881208ac) · 280842.0 | cscg-qh04 · 1 × RTX 4090 | 658.002 | `a61fe3a8e00a3fe5c0aec77c37299160bfa4338ec5e2248514ca4578882cd638` |

Both Steps verified the same 25 model files and original cat.png. Swift and Jinja each processed 51 text positions and 1,355 image and text positions, generating 9 and 27 tokens. The original reply equality assertion passed. Input IDs, input embedding digests, generated tokens and reply digests matched across engines. All 72 last-position vocabulary vectors matched exactly across 9,226,224 finite FP32 values at the original absolute and relative tolerances of 0.01.

The observer missed instance-bound methods in 280626.0 and 280630.0. Step 280691.0 passed the reply check but missed the score tolerance. Selecting eager attention through the model's use_flash_attn=False option matched native text scores and multimodal input embeddings in 280711.0. The image turn still differed. CUDA probes 280784.0 and 280789.0 isolated rounding in scalar powers for rotary frequencies. Step 280835.0 verified the detached FP32 CUDA powf change for three bases and passed three tests on each backend.

The candidate retained the private Transformers subclass check, cuBLAS 12.4.5.8 and cuDNN 9.19. No Jittor backend fallback occurred. This result covers prediction scores under the stated configuration. Fixed baseline acceptance, performance and other input lengths remain outside this check.

[JSON](b-astra2-internvl3-9b-l2-20261220.json) · [L1](b-astra2-internvl3-9b-20261219.en.md)
