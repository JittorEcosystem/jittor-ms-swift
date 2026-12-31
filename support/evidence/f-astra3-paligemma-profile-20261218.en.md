# paligemma-3b-mix-224 configuration check

`tests/test_align/test_template/test_vision.py::test_paligemma` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-paligemma-profile-20261218.json)

Native step 276173.0 and Jittor step 276321.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.56.2. Sampled Jittor memory peaked at 11,838 MiB with zero fallbacks.

For the detect cat request on cat.png, each backend returned the exact expected string `<loc0000><loc0000><loc1022><loc1022> cat`. Step 276232.0 timed out in the vision forward pass after initial compilation. Step 276321.0 reused the compiler cache and completed the test in 84.86 seconds.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Exact cat label and four location tokens. Logged replies matched across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
