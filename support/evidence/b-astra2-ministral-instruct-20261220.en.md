# mistralai/Ministral-3-8B-Instruct-2512-BF16 · configured CUDA L1

`tests/test_align/test_template/test_vision.py::test_mistral_2512` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`

ModelScope `mistralai/Ministral-3-8B-Instruct-2512-BF16` · `0dbf3b5c2779c80c50eea4d76fe65d805ab0021e` · Transformers 5.7.0

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.13.0+cu130 · `278995.0` | cscg-qh04 · 1 × RTX 4090 | 18.718 | `8b89c3061d6865681f26e955a86f11582956ac9a1aa55d252625e245f9b7dfda` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/a4d20e297f3d92814ee719243273706f8b8ddfa4) · `279809.0` | cscg-qh04 · 1 × RTX 4090 | 581.542 | `54a35bc2a66f6c22e3598612acb46a86256be8c7a8c5709651e8732c7b284f18` |

Each run passed one test with no failures, errors or skips. Each Step verified 18 files and matched the transfer receipt to its own job. Pytest setup supplied names imported at script entry. The test file digest stayed unchanged. Both replies matched the 256-character prefix required by the original test.The original cat.png digest was verified. The candidate converted grouping dimensions to tuples and checked 3,136 image positions. All 531 parameter tensors were on cuda:0 before inference.

The candidate used an issubclass check in a private Transformers copy, cuBLAS 12.4.5.8 and cuDNN 9.19.0.56. The Jittor backend fallback counter was zero. Full reply digests matched across runs. Layer-level numerical parity, quality and default installation remain unverified. See the [run record](b-astra2-ministral-instruct-20261220.json).

Candidate `291972.0` fixed the template date to 2026-12-20 to reproduce the input digest from native `280659.0`. With separate YaRN products and FlashAttention, all 131,072 first-step scores matched. Only two inverse-frequency buffers differed across 148 prefill checkpoints against `281032.0`. All 128 generated tokens matched, but 2,678,239 scores exceeded tolerance starting at step 2. Maximum absolute error was 0.25. The original assertions passed with zero backend fallbacks. L2 failed. [JSON](b-astra2-ministral-decode-20261223.json)

Candidate `292558.0` passed [configured CUDA L2](b-astra2-ministral-instruct-l2-20261223.en.md) with exact full-vocabulary scores.
