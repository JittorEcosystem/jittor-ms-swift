# MiniCPM-V 2.5

`tests/test_align/test_vllm_vlm.py::test_minicpmv_2_5`

314545.0 (cscg-qh06, 14304 MiB) · 314602.0 (cscg-qh04, 14986 MiB)

Loading the checkpoint tokenizer.json directly restored BPE merges and line breaks. All 19 prompt tokens matched before image expansion, as did five image slices. Both runs used FP16 and a 7 GiB offload budget for language MLP projections with the original 4096 limit and 0.6 memory fraction. The candidate used Triton decoder attention.

Native and candidate steps each passed the upstream assertion on one RTX 4090. Memory figures above are sampled peaks. The candidate parent reported zero fallbacks at exit. Worker checks cover startup only. Token scores were not collected. This functional result grants neither L2 nor pinned acceptance.

[JSON](cuda-unit-314602.json) · [2d8cde5](https://github.com/JittorEcosystem/jittor-ms-swift/commit/2d8cde537a5b0e05148ee4cc5402e8a5237f5b65)
