# Keye-VL-8B-Preview

`tests/test_align/test_vllm_vlm.py::test_keye_vl`

Candidate 314744.0 passed the original assertion on one RTX 4090 on cscg-qh04 with a sampled peak of 15696 MiB. The parent reported zero fallbacks at exit. Worker checks cover startup only. Native 314626.0 failed the original text assertion. This adapted candidate result does not establish a paired, L2 or pinned pass.

Both used identical 2916 image patches, BF16, the 4096 limit, 0.6 memory fraction and 9 GiB language weight offload budget. The candidate retained upstream NumPy position arithmetic and copied int64 results into the three-row position buffer. Five boundary checks matched exactly. The candidate passed the 200-character prefix check. Native wording diverged after the common prefix.

[JSON](cuda-unit-314744.json) · [50d253c](https://github.com/JittorEcosystem/jittor-ms-swift/commit/50d253c4c2e873a808b3a0e2d453b982144d1730)
