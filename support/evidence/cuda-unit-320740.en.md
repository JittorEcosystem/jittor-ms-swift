# GLM-4.1V · vLLM

## CUDA v2 · scoped acceptance

Native 314868.0 and candidate 320740.0 passed the single-GPU test. The test prints a description. Both pytest outputs matched at the 64-token cap and described a blue-eyed kitten with dark stripes. The output includes a thinking tag. A longer final answer was not verified. In the separate matched V1 capture, the first 63 choices matched and the last differed, native 323 versus candidate 13.

Independent captures 320776.0 and 320777.0 each contained 9,699,328 valid scores, all finite. The candidate pytest used fail-on-fallback and reported zero parent fallbacks on exit. The separate candidate capture recorded zero fallbacks at every step. [Devices and digests](v2-infer-output-320777.json)

Acceptance covers the official response in the documented configuration. The test does not return scores or require training, restoration or performance targets. Additional score comparisons still fail at the original tolerances. No numerical L2, L3 or L4 credit is added. Earlier stage results follow.

`tests/test_align/test_vllm_vlm.py::test_glm4_1v`

Native step 314868.0 on qh04 and candidate step 320740.0 on qh13 each used one RTX 4090. The upstream test prints its reply without a text assertion. Each JUnit file contains one passing test. A separate check found identical replies with 741 prompt tokens and 64 generated tokens.

Both runs used BF16, 11 GiB of MLP weight offloading, a GPU memory fraction of 0.6 and a 4096-token limit. The isolated candidate used Jittor antialiased image resizing and TVM bicubic position sampling with border clipping and the native coordinate arithmetic order. Before pytest, a same-device comparison matched the coordinate, FP32 and BF16 digests for both grids, covering 41,859,072 elements across the 54 and 156 grids. The actual inference engine also used both grids.

The candidate took 419 seconds and peaked at 15,530 MiB in GPU samples. The parent reported zero fallbacks at exit. Worker checks cover startup only. After pytest passed, the process manager forcibly stopped the remaining engine process during cleanup. The launcher is private. This record covers adapted functional execution and position sampling only. Full-model token-level L2 and pinned acceptance are tracked separately.

## L2

320776.0 (cscg-qh04, 13,686 MiB) · 320777.0 (cscg-qh04, 15,530 MiB)

Native and candidate used one RTX 4090 each. Each called the upstream image inference helper separately without rerunning pytest. Both captured 64 steps with V1, Triton attention and synchronous scheduling. Only finite scores with a shared input prefix were compared. Absolute and relative tolerances were both 0.01. The first different choice was at step 64. 4,490,399 of 9,699,328 comparable scores exceeded tolerance. Maximum absolute error was 0.4140625. At step 1, 97,363 values already exceeded tolerance. At step 64, native chose 323 and the candidate chose 13. Each choice led the alternative by 0.25. Both runs reported engine process cleanup warnings after capture. L2 failed. Pinned acceptance remains open.

[JSON](cuda-unit-320740.json)
