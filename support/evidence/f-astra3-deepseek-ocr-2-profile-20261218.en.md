# DeepSeek-OCR-2 configuration check

`tests/test_align/test_template/test_vision.py::test_deepseek_ocr_2` · [d6f28ba8c](https://github.com/King-Wood-Shen/jittor/commit/d6f28ba8cb871580f49ffb22760ae7325398a343) · [JSON](f-astra3-deepseek-ocr-2-profile-20261218.json)

Native step 276101.0 and Jittor step 276486.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.46.3. Sampled Jittor memory peaked at 8,918 MiB with zero fallbacks.

Both backends used FlashAttention 2, the original ocr.png and a limit of 256 new tokens. Each matched the entire expected Chinese passage exactly. Step 276205.0 lacked 1D linear interpolation for a rank-three relative position tensor. Step 276283.0 allocated CUDA scratch storage when concatenating CPU token types. The fixes reuse single-row bilinear resize and input-scoped concatenation. Steps 276344.0 and 276403.0 timed out during the vision forward pass and extension build. Step 276486.0 reused cached objects and passed in 330.29 seconds of test time.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

All 415 OCR characters. Logged replies matched across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
