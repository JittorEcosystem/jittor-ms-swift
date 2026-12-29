# Step-Audio-2-mini · CUDA L1/L2

`tests/test_align/test_template/test_audio.py::test_step_audio2_mini`

MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · `stepfun-ai/Step-Audio-2-mini` · `3deee647`

The unmodified official test and helper functions passed on both backends. Only the device selector was bound to the allocated GPU. Each run used one RTX 4090, Transformers 4.53.3, the original 128-token limit and a single offline audio input. Both JUnit files contain one pass and no skips. Both logs contain the exact answer required by the original assertion. L2 covers the returned text only. Training, performance and logit parity were not tested.

The Jittor run used a candidate configuration. CPU preprocessing used TorchAudio 2.11 resampling and Torch 2.11 log-Mel computation in separate processes. The model ran on Jittor CUDA with zero reported backend fallbacks. The configuration used cuDNN benchmarking off, BF16 layer normalization, contiguous input packing for transposed projections and basic integer indexing for scalar integer tensors. A CUDA check confirmed that nested slice writes reached the parent tensor only after the indexing correction. This result does not cover an unmodified installation or a Jittor-only audio frontend.

| Backend | Step | Node | JUnit (s) | JUnit SHA-256 |
|---|---|---|---:|---|
| PyTorch | 249415.0 | cscg-qh13 | 9.547 | `8d2ea438485600dd122fc14a0c15dfb03d9d26fbbda3ab896b98f7bc0d055566` |
| Jittor | 315202.0 | cscg-qh06 | 575.164 | `8f9135eccd2af4f473ea2c79685075b1843c7d0caff3fbbfbea94c2a4df2b4fe` |

SHA-256

- test_audio.py · `ce21829b526f1f4b59831ca7918d3af6f62fbb236585e85a0e39548c8e5e2cb9`
- WAV · `cb86b70e0c77767a97c7a6faebf520cd0ac73b948540a497560d5b2fbef3744c`
- Both responses (UTF-8) · `445a74cfaf7c222b4e3d9793a3bfa825ec5f44176fe2538d8f2cef831cd5c195`
- Jittor runtime · `0ef293674c668cb5ff2f43b5f5b690be4381fc4a76674e99f851cce309b0d6c0`
