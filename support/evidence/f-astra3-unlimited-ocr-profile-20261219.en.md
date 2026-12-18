# Unlimited-OCR configuration check

`tests/test_align/test_template/test_vision.py::test_unlimited_ocr` · [e11e70293](https://github.com/King-Wood-Shen/jittor/commit/e11e702936553af9fe8a2b992e0e6b6ad942538f) · [JSON](f-astra3-unlimited-ocr-profile-20261219.json)

Native step 275395.0 and Jittor step 278000.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.46.3. Sampled Jittor memory peaked at 13,920 MiB with zero fallbacks.

All 16 model files matched individually. Both runs used the original image and the 256-token cap. Jittor e11e70293 reused the verified 64- and 128-dimensional BF16 kernels. The official test prints the reply without asserting text or coordinate equality. Both generated 256 tokens and stopped within the final coordinates. The first divergence was at token 27. The second header box was [97, 35, 186, 93] on native and [97, 36, 184, 93] on Jittor. This verifies execution of the original case only.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.
