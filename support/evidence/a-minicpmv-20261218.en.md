# MiniCPM-V 2.6 video inference · CUDA L1 / L2

`tests/test_align/test_template/test_video.py::test_minicpmv` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `95ce44fb6829114965e3a8f5c15865bcc2726d5d65c2a50a206369b57d5d6067`

`OpenBMB/MiniCPM-V-2_6` · ModelScope `9b7bcc077654ab782886360916e29b3d6b38c885` · Transformers 4.56.2 · `baby.mp4` SHA-256 `fc6562a172eb9cb3c760a3c9992349c1faa2c793c112b7b9e50bd5cb17c2164d`

| Framework | Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---|---:|---|
| PyTorch 2.13.0+cu130 | 275687.0 | cscg-qh04 · 1 × RTX 4090 | 18.040 | `07c68f3d4c680ee7c8042f558672925a135ce80678a59e4a6d90e2fe7c25c9cf` |
| Jittor 2.0.2 | 276207.0 | cscg-qh06 · 1 × RTX 4090 | 728.222 | `b6fa2e803ade71db130b4b2f061f76c772ca9ce97ff0f8906f88680aae9a357b` |

Both runs passed one test with no failures, errors or skips. Each engine handled a greeting followed by a video description with both the default and Jinja templates. The original seed of 42, zero temperature and 128-token limit were retained. Each run read the verified video twice. All 532 Swift source digests were unchanged, with zero candidate fallbacks and one image processor argument deprecation warning.

The test has no text equality assertion. The two templates produced identical video descriptions within each engine but different descriptions across engines. The table gives character counts and UTF-8 digests.

| Framework | Characters | SHA-256 |
|---|---:|---|
| PyTorch | 169 | `d6a1ef0334547f519c5e6fdeb62aa53c896e2976854ff38e4664467556e6c31d` |
| Jittor | 142 | `7dca8bc3f72a1340d5ead097d2a5e0dd3407fcc8653771e714f8ba7d5dd0d1d4` |

[Jittor `cca0a1e01ead3c384c2665a2a8540115066b0f70`](https://github.com/King-Wood-Shen/jittor/commit/cca0a1e01ead3c384c2665a2a8540115066b0f70) · official.json SHA-256 `ddff4bee6f6668421d609ddd7de3066514fac9bb1a89965931b7cc911745b8c9`

## Configured CUDA L2 for the original video

PyTorch 2.13.0+cu130 (Transformers 4.51.3) / Jittor 2.0.2 (Transformers 4.51.3)

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| 281455.0 | cscg-qh11 · 1 × RTX 4090 | 19.606 | `8f28306affddc56ec3e683f10bf47ece221382005f1d7ce6d359904e00ae1cd5` |
| 281823.0 | cscg-qh06 · 1 × RTX 4090 | 46.056 | `6aca4c6573cdefa5125f3f1d7342331e4b7461e12d4d1022070fe76e024ec9f7` |

Both Steps verified the same 25 model files and baby.mp4. The original test passed on both engines with seed 42, temperature zero and the 128-token limit. The greeting and video turns used 20 and 710 input positions and generated 9 and 106 tokens per template. Swift and Jinja input IDs, initial BF16 embeddings, token IDs and replies matched across engines. All 34,883,180 BF16 vocabulary scores at the generated positions matched bit for bit after FP32 conversion. No nonfinite values, zero-mask differences or violations at absolute and relative tolerances of 0.01 occurred.

The isolated rebuild used the same sources and compiler flags for all 11 objects in the two FlashAttention libraries. The candidate used selected modules from [Jittor 3a9468f07](https://github.com/King-Wood-Shen/jittor/commit/3a9468f077911662105efcc468757c28ba9aca9a), cuDNN 9.19 and synchronous execution. The matrix and factory modules came from [8f005d97d](https://github.com/King-Wood-Shen/jittor/commit/8f005d97d61d64b90f04c86711b95c96d04959ca). With `JT_CUDA_PACK_BF16_BMM=1`, the candidate materialized transposed BF16 operands for batched inference. The 2.6 resampler uses its own projection path. The candidate checked the origin of optional projection modules only when loaded. The two libraries and 30 build records retained their hashes during inference. Backend fallbacks were zero. This evidence covers the stated configuration only. Earlier discrepancies remain recorded above. Training recovery and performance were outside the scope of this inference test.

- 281455.0 receipt SHA-256 `f9246ecc6e5a65ef560f8eb000a1b47cc45128292eac39785b035e7a795e09e2`
- 281823.0 receipt SHA-256 `d17ca84d7caca55b106651ac86ddb15607551a34792d86ec82a370352a3a15c9`
- L2 SHA-256 `fd1328bf957975ee3a746cd673737ab4bf6da9262dd01b2ecf333eee3f650788`
