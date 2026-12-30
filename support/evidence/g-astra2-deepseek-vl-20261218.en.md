# DeepSeek-VL image question answering with LMDeploy · CUDA L1/L2

`tests/test_align/test_lmdeploy_vlm.py::test_deepseek_vl` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `7e8d2c1a71517655fa20ac8642a62a8d86c65ec68c116f434957a02438149255`

`deepseek-ai/deepseek-vl-1.3b-chat` · ModelScope `ae7bb9b86f42d36582504dda6b123b7f7c80cbbc` · `cat.png` SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.5.1+cu124 · `275662.0` | qh04 · 1 × RTX 4090 | 12.316 | `0ef7d563716f98e237bd800629ed5f4be02a2f8181a2098469a380aeedc260a8` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/b386c9923534a2504f23f39eb1b4d6530dc5c08b) · `275598.0` | qh04 · 1 × RTX 4090 | 145.630 | `9d60858adf79c4c86d3dcdfa9cb165f7f6a0f18e83a85afbc0a0b01cdf52cf6f` |

Each run passed one test with no failures, errors or skips. Each compared Swift and LMDeploy 0.7.1 pipeline answers using the original image, prompt, 64-token limit and exact equality assertion. Pytest setup supplied the three Swift names imported by the script entry point. The offline directory retained the model name for original template selection. Transformers versions were 4.48.3 for native and 4.56.2 for the candidate.

Both candidate paths ran the vision tower and projector on Jittor at `cuda:0`. Each FP16 input had shape `[1,3,384,384]`. FP32 encoder and projector outputs had shapes `[1,576,1024]` and `[1,576,2048]`. Fallback counts were zero at all four observations and before and after execution. All 532 Swift source digests stayed unchanged. Sampled candidate memory peaked at 21,042 MiB. TurboMind generated the text. The assertion compares paths within each environment. Cross-environment numerical parity, answer quality, performance and default installation remain unverified.

Both private LMDeploy copies handle null architectures and use `seq=512` for GEMM startup tuning. The candidate limits `RTLD_DEEPBIND` to TurboMind loading and propagates asynchronous producer errors to the caller. Retained failures include meta reconstruction `275476.0` and PIL resizing `275499.0`, resolved by personal commits `fa5de0516` and `b386c9923`. Pipeline timeout `275526.0` was traced in `275563.0` to a missing model name during template selection. Historical native run `254804.0` set top_p explicitly. This review uses unmodified upstream run `275662.0`.

Execution receipt SHA-256 `51c306b78f16c3f6ddfb7ce35ba48eba0347ed2538d490dcaff6eaba3e7ee5a4`, vision trace SHA-256 `8e5280331a0cab9e466aad793024ac31a9498b2add0753a84e96319f2cb977d7`.

## Same-GPU image response comparison

The existing L1 stands. On 2026-12-19 native Step `278161.0` and candidate Step `278162.0` each called the original `_infer_image` once on the same RTX 4090 on qh04. They used the model revision, image, prompt and respective environments above. Both steps exited successfully. Candidate fallback counts were zero before and after inference and at both vision observations.

The [array and output digests and differences](g-astra2-deepseek-vl-20261219.json) show identical pixels and 625 matching input IDs. The final arrays returned by TurboMind each contained 65 identical IDs. This length measures the low-level engine return value. The upstream request retained `max_tokens=64`. All 298 characters of the response matched.

After FP32 conversion, maximum absolute differences were 1.617798 for encoder outputs and 0.757661 for projections. Mean absolute differences were 0.005325 and 0.005997 respectively. This comparison had no predetermined intermediate tensor tolerances and lacked a complete parameter and buffer audit. It establishes output agreement only. L2 and full acceptance counts remain unchanged.

## Vision replay after fixes

On 2026-12-21, candidate `283191.0` replayed the pixels from `278161.0` through the vision encoder and projector on a different RTX 4090. It used cuDNN 9.1.0.70 and private branch changes for FP16 LayerNorm, linear layers and [FlashAttention split-KV](https://github.com/King-Wood-Shen/jittor/commit/3a9e0f5237b59965a3b8f099300734530f029078). It reused the build cache after `283098.0` timed out during compilation. FlashAttention recorded 24 hits and the backend recorded zero fallbacks.

The [comparison](g-astra2-deepseek-vl-20261221.json) matched all 310 parameters against native `281673.0`. Neither side had buffers. All 23 shared checkpoints matched. The candidate did not separately capture the input to the first block’s attention output projection. After conversion from FP16 to FP32, all 589,824 encoder values and 1,179,648 projector values matched the arrays from `278161.0` byte for byte. This replay covers vision only. TurboMind weight imports and full vocabulary scores remain unchecked. L1 is unchanged.

## CUDA L2 for the fixed Swift image request

Native `283262.0` and [Jittor](https://github.com/King-Wood-Shen/jittor/commit/1c5326234abce6d0443cbf0e8df75a52126fcaae) `283669.0` each ran the original `_infer_image` once on separate RTX 4090 cards on qh04. Both exited successfully. The observer requested generation logits without changing sampling or the 64-token limit. The earlier candidate `283520.0` timed out compiling FlashAttention. The retry reused its cache. All 532 Swift file hashes stayed unchanged. The candidate vision tower and projector used Jittor CUDA tensors with zero fallback.

The [independent audit](g-astra2-deepseek-vl-l2-20261221.json) verified all 171 FP16 tensors passed to TurboMind after successful copy calls. Names, shapes, dtypes and hashes of all 1,652,656,128 values expanded to FP32 matched. No destinations remained. This checks the import interface, excluding internal repacking. The candidate pixels, encoder and projector outputs matched the saved native arrays from `278161.0` byte for byte. The 310 vision parameters and empty buffer lists were checked separately above.

Both runs matched all 625 input IDs, 65 engine IDs and the 298-character answer. All 6,656,000 finite FP32 scores matched byte for byte. The 65 rows were distinct and nonconstant. Every argmax matched the emitted ID. This independent L2 review supplements the original L1 results without rerunning the pipeline. The diagnostic script itself does not grant acceptance. Synchronized performance and peak memory remain open at L4. Full acceptance and default installation remain unverified.

## Repeated requests on a warm engine

Step `283779.0` on one RTX 4090 failed with exit code 1. The native process verified seven identical answers. The candidate matched the first answer, then failed the combined answer equality and positive elapsed time check during the second warmup. The second answer was not saved. Four cuBLASLt algorithm IDs changed between requests. Two more shapes retained the same ID but changed split-K. The logs do not establish causality. No paired performance ratio is available. L2 covers a single request only.

The cached Linear FP16 bias fix passed three regression tests in single-GPU step `284147.0`. Repeated inference in `284288.0` on one RTX 4090 still failed on the second reply. The first 298 characters matched native exactly. The second reply had 324 characters and shared only the first 10. Identical image input hashes produced different encoder output hashes. All four vision checkpoints reported zero fallbacks. Repeatability and L4 remain open. [JSON](g-astra2-deepseek-vl-repeat-20261221.json)

Vision diagnostic `284861.0` on one RTX 4090 ran two calls each with automatic graph replay off, on and off again using the same pixels and weights. Only the first encoder and projection outputs matched native. The second call already diverged with replay disabled. All six checks recorded zero fallbacks. The diagnostic exited with code 1. Disabling replay alone did not restore parity. [JSON](g-astra2-deepseek-vl-replay-20261221.json)

Single-GPU diagnostic `285205.0` recorded identical observations at 481 points across two calls. The second encoder output differed from the previous diagnostic and the reproduction check failed. With observation limited to the final stages, `285243.0` on one RTX 4090 found that 533,086 of 589,824 values already differed at the input to the final normalization. The maximum absolute difference was 0.6875. Two isolated replays per input exactly reproduced the respective normalization outputs in all four trials. Encoder output hashes were unchanged across projection. Results varied with instrumentation, so the first divergent operation remains unresolved. [JSON](g-astra2-deepseek-vl-norm-20261221.json)

[Repeated replies and paired performance with automatic graph replay disabled](g-astra2-deepseek-vl-l4-20261221.en.md)
