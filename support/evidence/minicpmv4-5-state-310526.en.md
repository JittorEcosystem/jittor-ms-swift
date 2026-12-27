# OpenBMB/MiniCPM-V-4_5 · CUDA L2

`tests/test_align/test_template/test_vision.py::test_minicpmv4_5` · `ff512877` · [L2](f-astra2-minicpmv45-l2-20261220.en.md) · [L4](f-astra2-minicpmv45-l4-20261221.en.md) · [JSON](minicpmv4-5-state-310526.json)

- 310445.0 · cscg-qh04 · 1 × RTX 4090 · 00:01:10 · 0:0
- 310526.0 · cscg-qh04 · 1 × RTX 4090 · 00:01:44 · 0:0

Transformers (native / candidate) · 4.56.2 / 4.51.3

Only model loading was tested here. All 852 parameter and buffer entries matched in type, shape and SHA-256 of FP32 values. We verified the archived JUnit reports and matching input, response, token and score digests from 281056.0 / 281347.0. The prior comparison of 38,847,488 scores and the original timing evidence apply to the recorded configuration.

The isolated candidate uses SLEEF 3.8 FP32 powers for the text rotary frequencies. On CUDA the original and revised paths produced identical BF16 sine and cosine values over 348 positions (89,088 values, zero backend fallback).

The comparison after 310445.1 failed only at inv_freq[37]. The native and candidate Transformers versions follow the original L2 pair.
