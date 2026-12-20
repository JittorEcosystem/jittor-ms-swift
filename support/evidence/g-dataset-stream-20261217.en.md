# Qwen2-7B streaming dataset inference on CUDA at L1

[`tests/infer/test_main.py::test_dataset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py#L18) · `Qwen/Qwen2-7B-Instruct` · `AI-ModelScope/alpaca-gpt4-data-zh#10`

The original Transformers backend streamed ten frozen requests. Native PyTorch and Jittor each used one RTX 4090 and completed all ten requests. Each JUnit report records one pass with no failure, error or skip. The first Jittor step 268957.0 exited before model loading after rebuilding jit_utils. A restart in the same job passed without fallback. The original contains no numerical assertion. This review adds L1 only and leaves the full acceptance count unchanged.

| Backend | Step | JUnit SHA256 |
|---|---|---|
| PyTorch | `247520.0` | `9dbbbe9e6bfb6b5b93400cd50df42002b0ca26c3d7281e71bbc48fe31808b6bf` |
| Jittor | `268957.1` | `15ca6d3223e5f8220b3fbae8fe84d720a882ed41f1a74e3e4abc9843db8ff1fa` |

## First differing tokens

280504.0 stopped at two extra null metadata fields in the candidate messages. After verifying both nulls, 280536.0 exposed a vocabulary size assumption in the observer. The corrected check uses all 152,064 entries from the verified 7B configuration. These failures occurred outside the official tests.

280540.0 compared ten reconstructed contexts on one RTX 4090 on cscg-qh04 in 1,353 seconds. Each context contained the system and user prompt and the common response prefix before the first differing token, reconstructed from the two original JSONL files. The ten prompts had 280 tokens in total. The common prefixes ranged from zero to twelve tokens.

Transformers 4.56.2 ran one uncached BF16 forward per context per backend with SDPA. All 1,520,640 last-position scores and all ten argmax IDs matched exactly with zero candidate backend fallbacks. This does not reproduce historical sampling or the full cached decoding sequence. The original replies differed on all ten requests.

SHA-256 (NPY) `45643f804c3de5d73b090783dd8d00677735cb0f254735263b9eeb181f774676`

## CUDA L2 for frozen cached decoding

The two original CUDA L1 runs above remain unchanged. This numerical comparison uses Qwen2-7B-Instruct revision `39693e977abe9d530648468641ad032a02ba93f7`, Transformers 4.56.2, BF16, SDPA and seed 42. Each step below used one RTX 4090 on cscg-qh04.

280596.0 saved the complete PyTorch reference before the candidate stopped at a buffer mismatch. All 339 parameter digests matched by name, shape, dtype and value after FP32 conversion. In 280612.0 the host initialization of the 64 FP32 RoPE frequencies followed by CUDA transfer reproduced the reference. At index 37 the power and reciprocal each differed by one FP32 unit in the last place. The frequency difference was 2.91e-11.

280619.0 used [Jittor d3d164c79](https://github.com/King-Wood-Shen/jittor/commit/d3d164c798659cf342ec3d578a787483d8fe5630). It copied the verified reference frequencies into the existing nonpersistent buffer before decoding, preserving object identity and alias relationships. The parameter and buffer digests matched. The run used the ten original prompts (280 tokens) and retokenized the saved native responses with one EOS each. All ten texts round-tripped. Input IDs, masks and position IDs matched in order, with cache lengths checked at every step.

Across 2,829 positions all 430,189,056 full-vocabulary scores were finite and identical after FP32 conversion. The maximum absolute error was zero with atol and rtol both 0.01. Zero masks and argmax IDs matched, with zero candidate fallbacks. This L2 covers next-token scores on the frozen paths only. The original sampled token IDs were unavailable. Independent sampling, the default buffer initialization and end-to-end acceptance remain outside this result. Inference requires no backward pass or training recovery, and the test has no performance requirement.

| Step | JSON SHA-256 |
|---|---|
| 280596.0 PyTorch | `61ea33e55dc8b109fa2d82be018ce2784b69bdaeecf1b14081dfb544c4edf2e0` |
| 280596.0 Jittor | `f2cb54450bf0b194d497c32e6f2e8ee0bc0990cc0cf7591e049f6d10aab4cc3c` |
| 280612.0 RoPE | `897c79021144f67c5210a158ff45be718fc9d92e1d971b0a9fcd19090330503a` |
| 280619.0 Jittor | `c804b79fe29fd11dda568728a06e8ff9f58c6d4c4ea060fd576cab46d89ffafe` |

## Independent generation on the ten prompts

Steps 280874.0 (PyTorch, 130 seconds) and 280890.0 (Jittor, 00:25:32) used GPU 6 on cscg-qh04, one RTX 4090 per step. Each process generated one request at a time from the original ten prompts using Transformers 4.56.2, BF16 SDPA and CUDA seed 42 set once before the first request. Temperature was 0.7, top-p 0.8, top-k 20 and repetition penalty 1.05. All 339 parameters matched. Jittor used the shared 64-value RoPE buffer described above and the [CUDA sampling fix](https://github.com/King-Wood-Shen/jittor/commit/3bf2e26a18699167b98eac8971ea9876dcaf0451).

All 2,999 sampled IDs including EOS matched. Input IDs, masks, positions and cache positions matched step by step. All 456,039,936 FP32 generation scores were finite and equal, with no zero-mask, argmax or backend fallback differences. Both tolerances were 0.01. None of the new native replies exactly reproduced its historical JSONL text. The comparison covers fresh independent generation, with no claim of recovering the old random stream.

Full acceptance combines the original streaming L1 and the paired CUDA L2 on these ten prompts with a shared rotary buffer. This inference case has no backward, training, recovery or performance requirement.

SHA-256 (PyTorch / Jittor JSON) `cfad8b5528aa5cb9e01f9733edf742c840e3c5139bdae61d7bb8e80ba2d87128` / `d66788a7ffa58085f270b6b9391baca6034fba5110555963f92d86a0bb0f90e0`
