# Kimi-VL-A3B-Instruct

`tests/test_align/test_vllm_vlm.py::test_kimi_vl`

315247.0 (cscg-qh10, 15008 MiB) · 319377.0 (cscg-qh06, 15524 MiB)

Both runs used BF16, a 0.6 memory fraction, a 4096-token limit and a 23 GiB expert offload setting. The candidate used vLLM 0.29 with VLLM_MLA_DISABLE=1 and TRITON_ATTN, expanded keys and values in LBHNC layout and padded the RGB image with black borders using PIL. Both runs took 808 input tokens and generated 64. This leaves compressed MLA writes unverified. The response strings differed.

Native and candidate steps each completed the upstream test, which prints the response without a text assertion on one RTX 4090. Memory figures above are sampled peaks. The candidate parent reported zero fallbacks at exit. Worker checks cover startup only. Token scores were not collected. This functional result grants neither L2 nor pinned acceptance.

The candidate step took 466 seconds, including 436.70 seconds in pytest. Model loading took 56.20 seconds, including 25.74 seconds for weights. Engine initialization took 158.90 seconds for profiling, KV allocation and warmup. The optional DeepGEMM probe warned that libtorch.so was unavailable. The selected MoE backend was TritonExperts.

[JSON](cuda-unit-319377.json) · [2c93650](https://github.com/JittorEcosystem/jittor-ms-swift/commit/2c93650850640274be6bd3fb9eadc6e35307d790)
