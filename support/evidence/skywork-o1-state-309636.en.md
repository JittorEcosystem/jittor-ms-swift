# Skywork-o1-Open-Llama-3.1-8B · CUDA L2

`tests/test_align/test_template/test_llm.py::test_skywork_o1` · `ff512877` · [L2](a-astra2-skywork-o1-20261221.en.md) · [JSON](skywork-o1-state-309636.json)

- 309549.0 · cscg-qh11 · 1 × RTX 4090 · 00:00:59 · 0:0
- 309636.0 · cscg-qh04 · 1 × RTX 4090 · 00:01:44 · 0:0

The archived JUnit reports, token IDs, replies and all 16,416,768 finite scores from 284545.0 / 284545.1 were verified. Only model loading was repeated. The two manifests match across all 292 parameter and buffer entries including dtype, shape and SHA-256 of FP32 values. This result covers the recorded Transformers 4.51.3 configuration.

The comparison after 309575.0 failed only at inv_freq[29] (absolute difference 2.3283064365386963e-10). The isolated candidate rounds both interpolation products separately in FP32 before addition. On CUDA the old and fixed paths matched for all 36,864 BF16 sine values and 36,864 cosine values at positions 0–287 with zero backend fallback. This supports reuse of the recorded generation only.
