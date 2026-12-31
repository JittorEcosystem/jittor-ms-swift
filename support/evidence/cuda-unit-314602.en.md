# MiniCPM-V 2.5

## CUDA v2 · scoped image description

Native 314545.0 and candidate 314602.0 each passed the original single-GPU pytest assertion. Independent native 317251.0 and candidate 316274.0 returned the same full description of a blue-eyed kitten. Both passed a second check of the official `response` expression. All 64 generated IDs matched and all 8,208,384 scores per side were finite. The candidate pytest used fail-on-fallback and recorded zero parent fallbacks at exit. The independent candidate trace recorded zero fallbacks at every step. [Devices and digests](v2-image-text-321265.json)

Acceptance covers the text output in the listed configurations. The official entry point returns no scores and requires no training, restoration or performance target. The additional score comparison still fails at its original tolerances. No numerical L2, L3 or L4 credit is added. Default configurations remain outside scope. Earlier stage results follow.

`tests/test_align/test_vllm_vlm.py::test_minicpmv_2_5`

314545.0 (cscg-qh06, 14304 MiB) · 314602.0 (cscg-qh04, 14986 MiB)

Loading the checkpoint tokenizer.json directly restored BPE merges and line breaks. All 19 prompt tokens matched before image expansion, as did five image slices. Both runs used FP16 and a 7 GiB offload budget for language MLP projections with the original 4096 limit and 0.6 memory fraction. The candidate used Triton decoder attention.

Native and candidate steps each passed the upstream assertion on one RTX 4090. Memory figures above are sampled peaks. The candidate parent reported zero fallbacks at exit. Worker checks cover startup only. Token scores were not collected. This functional result grants neither L2 nor pinned acceptance.

[JSON](cuda-unit-314602.json) · [2d8cde5](https://github.com/JittorEcosystem/jittor-ms-swift/commit/2d8cde537a5b0e05148ee4cc5402e8a5237f5b65)

## Separate score comparison

Native 316273.0 and candidate 316274.0 each ran on one RTX 4090 for 146 and 129 seconds, respectively. Sampled peaks were 14,304 and 14,986 MiB. Both probes used the FP16 and offload settings above and called the upstream inference helper without rerunning pytest. Both exited zero. The candidate recorded zero fallbacks at every step.

Both responses matched all 309 characters in the original assertion. The sampled and highest-scoring tokens agreed at all 64 steps. Using native scores as reference and diagnostic absolute and relative tolerances of 0.01 each, every step had some values outside tolerance. Across 8,208,384 scores, 6,919 exceeded tolerance. Maximum absolute error was 0.046875. L2 and pinned acceptance remain open.

[Per-step data](vlm-score-316273.json) · [Probe and checks](https://github.com/JittorEcosystem/jittor-ms-swift/commit/c9cc671c517007d184db43ce2ddbbbdd1daca417)
