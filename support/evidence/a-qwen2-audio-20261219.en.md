# test_qwen2_audio · CUDA L1/L2

`tests/test_align/test_template/test_audio.py::test_qwen2_audio` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `ce21829b526f1f4b59831ca7918d3af6f62fbb236585e85a0e39548c8e5e2cb9`

`Qwen/Qwen2-Audio-7B-Instruct` · `96cacd1e`

The original test passed once per backend without skips. Slurm constrained device access. All 532 upstream digests remained unchanged and the candidate recorded zero backend fallbacks.

The candidate used `CUDA_LAUNCH_BLOCKING=1`. This result covers synchronous execution only. Asynchronous execution and performance remain unverified. The inference test has no training state.

Both runs used Transformers 4.48.3 with Swift’s built-in `SWIFT_AUDIO_LOAD_BACKEND=soundfile_pyav`. The same 48 kHz mono WAV was resampled to 16 kHz. Both runs verified 14 model files and matched the fixed text with the default and Jinja templates. The native librosa run failed, so this result covers only the specified resampling backend.

WAV SHA-256 `7ed6d3ee56b1ced833778204d0a67a0110720df816166b80953bfe44aeb5d579`

All logged assistant replies matched exactly.

| Framework | Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---|---:|---|
| PyTorch | 278106.0 | cscg-qh04 · 1 × RTX 4090 | 7.642 | `f5b3078b41efd5b4841d3f93fff8ee51847cfb087d43080dab9fae6b17940a9f` |
| Jittor | 278109.0 | cscg-qh04 · 1 × RTX 4090 | 882.799 | `246e537dcf468ccf7f61dfc2d5a31a7909b1f583f34b45c86507aad0229dad19` |

Assistant replies · UTF-8 SHA-256

- PyTorch · `d8f57ef79d8a8b8d08bdd543daefe67e1dda9577d027fbdbac6a3ea1dcdd5cb8` · `d8f57ef79d8a8b8d08bdd543daefe67e1dda9577d027fbdbac6a3ea1dcdd5cb8`
- Jittor · `d8f57ef79d8a8b8d08bdd543daefe67e1dda9577d027fbdbac6a3ea1dcdd5cb8` · `d8f57ef79d8a8b8d08bdd543daefe67e1dda9577d027fbdbac6a3ea1dcdd5cb8`

[Jittor ea22e1755](https://github.com/King-Wood-Shen/jittor/commit/ea22e17555213ef83001307292cfc48b5d45d965) · official.json SHA-256 `1661de14d7122a9fedadac126eb5a8a699a7766a668b91906e66e72f8dd3c5b3`
