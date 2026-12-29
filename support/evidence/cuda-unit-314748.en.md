# MiniCPM-V 2.6

`tests/test_align/test_vllm_vlm.py::test_minicpmv_2_6`

Candidate 314748.0 passed the original assertion on one RTX 4090 on cscg-qh04 with a sampled peak of 14836 MiB. The parent reported zero fallbacks at exit. Worker checks cover startup only. Native 314338.0 failed the original text assertion. This adapted candidate result does not establish a paired, L2 or pinned pass.

Both runs used BF16, the 4096 limit, a 0.6 memory fraction and a 7 GiB language weight offload budget. All five image slices matched by hash. The candidate supplied first-axis indexing for the older vision module and temporarily added a batch dimension for unbatched unfold. Repeated and empty indices passed checks. Native output diverged in the second half of the caption.

[JSON](cuda-unit-314748.json) · [6ee8a1b](https://github.com/JittorEcosystem/jittor-ms-swift/commit/6ee8a1b80b10219bfc55688a1be827f7db1770d1)

Native step 316492.0 on one RTX 4090 at qh06 matched the candidate V1 runner, Triton language attention, FlashAttention vision backend and synchronous scheduling. The original text assertion still failed after 128 seconds. The first difference was at character 137. Re-encoded token 31 was `fur` instead of `gaze`. Candidate 314748.0 was retained without a rerun.
