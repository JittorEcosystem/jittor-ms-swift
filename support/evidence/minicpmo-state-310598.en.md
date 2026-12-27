# OpenBMB/MiniCPM-o-2_6 · CUDA L2

`tests/test_align/test_template/test_vision.py::test_minicpmo` · `ff512877` · [L2](f-astra2-minicpmo-image-l2-20261220.en.md) · [L4](f-astra2-minicpmo-image-l4-20261221.en.md) · [JSON](minicpmo-state-310598.json)

- 310598.0 · cscg-qh04 · 1 × RTX 4090 · 00:01:10 · 0:0
- 310598.1 · cscg-qh04 · 1 × RTX 4090 · 00:08:47 · 0:0

Transformers (native / candidate) · 4.51.3 / 4.51.3

Only model loading was tested here. All 1162 parameter and buffer entries matched in type, shape and SHA-256 of FP32 values. We verified the archived JUnit reports and matching input, response, token and score digests from 280710.0 / 281028.0. The prior comparison of 20,327,800 scores and the original timing evidence apply to the recorded configuration.

The isolated candidate uses SLEEF 3.8 FP32 powers for the text rotary frequencies. On CUDA the original and revised paths produced identical BF16 sine and cosine values over 789 positions (201,984 values, zero backend fallback).
