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
