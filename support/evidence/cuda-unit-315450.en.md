# Qwen2.5-Omni

`tests/test_align/test_vllm_vlm.py::test_qwen2_5_omni`

314248.0 (cscg-qh04, 15332 MiB) · 315450.0 (cscg-qh04, 16671 MiB)

The official assertion checks for a nonempty video response. The audio request is commented out. Both runs used the same baby.mp4, BF16, an 8192-token limit, 0.6 GPU memory utilization, eager execution and a 9 GiB CPU weight offload setting. The candidate used Triton Attention, synchronous scheduling, the audio tower path without optional FA2, scalar message handling and corrected MRoPE position writes. Offline checks with Decord produced 18 frames at 364×644 on both sides. After uint8 conversion, 25.5165% of channel values differed with a maximum absolute difference of 11. Native shutdown reported a resource tracker warning. The candidate logged optional library import and host cache cleanup warnings. Response equality was not verified.

Native and candidate steps each passed the upstream assertion on one RTX 4090. Memory figures above are sampled peaks. The candidate parent reported zero fallbacks at exit. Worker checks cover startup only. Token scores were not collected. This functional result grants neither L2 nor pinned acceptance.

[JSON](cuda-unit-315450.json) · [21c6b9e](https://github.com/JittorEcosystem/jittor-ms-swift/commit/21c6b9edbd5d47c42417fc0a6d384e651a513220)

## Separate score comparison after antialiasing

Omni kept FP32 through both axes and rounded once across all 18 frames. Both traces exclude incomplete prefill. Offline preprocessed arrays matched byte for byte. Native V2 and candidate V1 ran in 316067.0 / 316017.0, respectively, each on one RTX 4090. Both exited zero with 64 rows and the candidate recorded zero fallbacks at every step. These probes invoked the original inference helper without rerunning pytest.

The first token mismatch was at position 13 (one-based). For IDs 11 / 323, native scores were 23.5 / 23.5 and candidate scores were 23.5 / 23.625. Only the first 13 steps shared a prefix, including the divergent sample. Using the native reference and diagnostic absolute and relative tolerances of 0.01 each, 1,124,801 / 1,976,832 values exceeded tolerance. Maximum absolute error was 0.5. L2 and pinned acceptance remain open.

[Per-step data](vlm-score-316067.json) · [Probe code](https://github.com/JittorEcosystem/jittor-ms-swift/commit/d386d8ac0ebcd9dedc5ab9c00951449b87831442)
