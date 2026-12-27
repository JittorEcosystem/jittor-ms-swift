# mistralai/Ministral-3-8B-Reasoning-2512 · CUDA L2

`tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · `ff512877` · [L2](b-astra2-ministral-reasoning-l2-20261223.en.md) · [L4](b-astra2-ministral-reasoning-l4-20261223.en.md) · [JSON](mistral-2512-thinking-state-311093.json)

- 311093.0 · cscg-qh04 · 1 × RTX 4090 · 00:01:35 · 0:0
- 311093.1 · cscg-qh04 · 1 × RTX 4090 · 00:09:55 · 0:0

Transformers (native / candidate) · 5.7.0 / 5.7.0

Only model loading was tested here. All 535 parameter and buffer entries matched in type, shape and SHA-256 of FP32 values. We verified the archived JUnit reports and matching input, response, token and score digests from 281257.0 / 292547.0. The prior comparison of 33,554,432 scores and the original timing evidence apply to the recorded configuration.

The isolated candidate uses SLEEF 3.8 FP32 powers for the text rotary frequencies. On CUDA the original and revised paths produced identical BF16 sine and cosine values over 1070 positions (273,920 values, zero backend fallback).

The original YaRN interpolation order and tokenizer settings were preserved, including the tokenizer regex warning. The text rotary frequency and its original copy both matched.
