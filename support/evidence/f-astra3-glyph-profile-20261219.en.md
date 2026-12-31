# Glyph configuration check

`tests/test_align/test_template/test_vision.py::test_glyph` · [3ac24a2ed](https://github.com/King-Wood-Shen/jittor/commit/3ac24a2ed0b341789d9d31b9af44aab3a915daa2) · [JSON](f-astra3-glyph-profile-20261219.json) · [Swift 3376bb253](https://github.com/King-Wood-Shen/ms-swift/commit/3376bb253227dd74ca1cb952cf5e1f66beb0aefe)

Native step 277580.0 and Jittor step 277890.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.57.6. Sampled Jittor memory peaked at 20,620 MiB with zero fallbacks.

On the original source, 277520.0 recorded 1750 Swift tokens and 1751 Jinja tokens. Profile 3376bb253 follows the tokenizer template by appending /nothink to the user turn when thinking is disabled. Each two-image input contains that marker once and the two templates yield identical input IDs on each backend. Jittor 3ac24a2ed supports integral tensor repeat counts and 2D bicubic grid sampling with border padding, and allocates concatenation scratch space on the input device. Optional FlashAttention was disabled. Each backend passed the original Swift versus Jinja reply equality assertion. The descriptions differ across frameworks, so this records functional coverage for this profile only.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 scoped profile

One /nothink marker per prompt with thinking disabled. Both templates matched within each backend. Wording differed across backends. The test is pinned to ff512877. Native Swift used 3376bb25 and the candidate used 3376bb25. Only `template/templates/glm.py` differed among the 532 recorded candidate files. [Paired checks](vision-loader-pairs-20261231.json) record file digests and receipts. Count the adapted configuration once. Earlier failures remain recorded. This result makes no claim for the unmodified template, model L2, training or performance.
