# Qwen2.5-Omni

`tests/test_align/test_vllm_vlm.py::test_qwen2_5_omni`

314248.0 (cscg-qh04, 15332 MiB) · 315450.0 (cscg-qh04, 16671 MiB)

The official assertion checks for a nonempty video response. The audio request is commented out. Both runs used the same baby.mp4, BF16, an 8192-token limit, 0.6 GPU memory utilization, eager execution and a 9 GiB CPU weight offload setting. The candidate used Triton Attention, synchronous scheduling, the audio tower path without optional FA2, scalar message handling and corrected MRoPE position writes. Offline checks with Decord produced 18 frames at 364×644 on both sides. After uint8 conversion, 25.5165% of channel values differed with a maximum absolute difference of 11. Native shutdown reported a resource tracker warning. The candidate logged optional library import and host cache cleanup warnings. Response equality was not verified.

Native and candidate steps each passed the upstream assertion on one RTX 4090. Memory figures above are sampled peaks. The candidate parent reported zero fallbacks at exit. Worker checks cover startup only. Token scores were not collected. This functional result grants neither L2 nor pinned acceptance.

[JSON](cuda-unit-315450.json) · [21c6b9e](https://github.com/JittorEcosystem/jittor-ms-swift/commit/21c6b9edbd5d47c42417fc0a6d384e651a513220)
