# SenseNova-SI-1.1-InternVL3-8B configuration check

`tests/test_align/test_template/test_vision.py::test_sensenova_si` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-sensenova-si-profile-20261218.json)

Native step 276959.0 and Jittor step 277333.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.51.3. Sampled Jittor memory peaked at 15,960 MiB with zero fallbacks.

Offline model references resolve to the verified snapshot. Package paths accommodate the dotted version in the dynamic module name. Model Python file hashes match across both runs. Step 277233.0 checked BF16 FlashAttention CUDA kernels for dimensions 64 and 128. The default template and Jinja with the original explicit system message each ran a greeting and an image question. The original reply equality assertion passed.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Matching seven-character template replies. Logged replies matched across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
