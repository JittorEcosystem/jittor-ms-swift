# Qwen2-Audio

`tests/test_align/test_vllm_vlm.py::test_qwen2_audio`

315541.0 (cscg-qh04, 14730 MiB) · 315681.0 (cscg-qh04, 15580 MiB)

Swift resampled the original weather.wav to 16 kHz with librosa for the upstream request. Preflight matched all 32,800 samples, 51 audio tokens and 82 expanded tokens. Both sides used BF16, eager execution, an 8192-token limit and 0.6 GPU memory utilization. Native CPU offload was capped at 9 GiB for MLP weights. The candidate used a 13 GiB cap including attention projections and used Triton attention. Direct UVA access was disabled. Both earlier runs with default resampling failed the assertion.

Native and candidate steps each passed the upstream assertion on one RTX 4090. Memory figures above are sampled peaks. The candidate parent reported zero fallbacks at exit. Worker checks cover startup only. Token scores were not collected. This functional result grants neither L2 nor pinned acceptance.

[JSON](cuda-unit-315681.json) · [8f3a06f](https://github.com/JittorEcosystem/jittor-ms-swift/commit/8f3a06f108d8a385b4e4e76397a5a9da1dbc55f7)
