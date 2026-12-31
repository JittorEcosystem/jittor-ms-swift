# medgemma-4b-it configuration check

`tests/test_align/test_template/test_vision.py::test_medgemma3_vision` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-medgemma3-vision-profile-20261219.json)

Native step 276373.0 and Jittor step 277723.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.56.2. Sampled Jittor memory peaked at 11,922 MiB with zero fallbacks.

Default and Jinja replies passed the original equality assertion. Earlier runs differed at token 49, alternating between 12461 and 7217 even after changing reduction precision or attention settings. A separate diagnostic synchronized 32 vision checkpoints with identical results across both passes. The final run used `lazy_execution=0` with the optional FlashAttention extension disabled and no per-layer diagnostic hooks. All 128 generated token IDs matched across both templates and both backends in this run. Repeatability under default settings remains unverified.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Matching 557-character template replies. Logged replies matched across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
