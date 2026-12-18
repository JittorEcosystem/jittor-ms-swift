# MiniCPM-V 2.6 video inference · CUDA L1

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
