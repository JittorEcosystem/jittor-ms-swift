# MiniCPM-V 2.6

`tests/test_align/test_vllm_vlm.py::test_minicpmv_2_6`

Candidate 314748.0 passed the original assertion on one RTX 4090 on cscg-qh04 with a sampled peak of 14836 MiB. The parent reported zero fallbacks at exit. Worker checks cover startup only. Native 314338.0 failed the original text assertion. This adapted candidate result does not establish a paired, L2 or pinned pass.

Both runs used BF16, the 4096 limit, a 0.6 memory fraction and a 7 GiB language weight offload budget. All five image slices matched by hash. The candidate supplied first-axis indexing for the older vision module and temporarily added a batch dimension for unbatched unfold. Repeated and empty indices passed checks. Native output diverged in the second half of the caption.

[JSON](cuda-unit-314748.json) · [6ee8a1b](https://github.com/JittorEcosystem/jittor-ms-swift/commit/6ee8a1b80b10219bfc55688a1be827f7db1770d1)

Native step 316492.0 on one RTX 4090 at qh06 matched the candidate V1 runner, Triton language attention, FlashAttention vision backend and synchronous scheduling. The original text assertion still failed after 128 seconds. The first difference was at character 137. Re-encoded token 31 was `fur` instead of `gaze`. Candidate 314748.0 was retained without a rerun.

Native step 321231.0 passed on one RTX 4090 on qh04 in 167 seconds. Peak sampled VRAM was 14650 MiB. Only vision attention changed from 316492.0, using PyTorch SDPA with the MATH backend. The five BF16 slices ran on cuda:0 with reduced-precision reduction disabled. The original text assertion passed. The process reported one semaphore pending cleanup at shutdown. Candidate step 314748.0 was reused. Both adapted profiles passed the functional test. Baseline and numerical acceptance remain open.

## L2

Native step 321265.0 and candidate step 321264.0 each used one RTX 4090 on qh04 for score capture only. The candidate reported zero fallbacks. Both replies and all 64 tokens matched. With the native scores as reference and absolute and relative tolerances of 0.01, 1,362,741 of 9,706,624 scores exceeded tolerance. The maximum absolute error was 1.25. The first step alone had 139,760 mismatches. L2 failed.
