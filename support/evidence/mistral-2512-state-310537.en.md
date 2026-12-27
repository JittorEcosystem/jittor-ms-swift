# mistralai/Ministral-3-8B-Instruct-2512-BF16 · CUDA L2

`tests/test_align/test_template/test_vision.py::test_mistral_2512` · `ff512877` · [L2](b-astra2-ministral-instruct-l2-20261223.en.md) · [L4](b-astra2-ministral-instruct-l4-20261223.en.md) · [JSON](mistral-2512-state-310537.json)

- 310452.0 · cscg-qh04 · 1 × RTX 4090 · 00:01:01 · 0:0
- 310537.0 · cscg-qh04 · 1 × RTX 4090 · 00:02:41 · 0:0

Transformers (native / candidate) · 5.7.0 / 5.7.0

Only model loading was tested here. All 535 parameter and buffer entries matched in type, shape and SHA-256 of FP32 values. We verified the archived JUnit reports and matching input, response, token and score digests from 280659.0 / 292558.0. The prior comparison of 16,777,216 scores and the original timing evidence apply to the recorded configuration.

The isolated candidate uses SLEEF 3.8 FP32 powers for the text rotary frequencies. On CUDA the original and revised paths produced identical BF16 sine and cosine values over 1487 positions (380,672 values, zero backend fallback).

The original YaRN interpolation order and tokenizer settings were preserved, including the tokenizer regex warning. The text rotary frequency and its original copy both matched.

Only those two buffers differed after 310452.1, at index 37.
