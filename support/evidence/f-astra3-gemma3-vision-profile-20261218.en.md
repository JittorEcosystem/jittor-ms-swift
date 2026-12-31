# gemma-3-4b-it configuration check

`tests/test_align/test_template/test_vision.py::test_gemma3_vision` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-gemma3-vision-profile-20261218.json)

Native step 276152.0 and Jittor step 276281.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.56.2. Sampled Jittor memory peaked at 12,458 MiB with zero fallbacks.

The first 80 characters of both the default and Jinja replies matched the official expected text. Step 276199.0 timed out during the vision forward pass after initial compilation. Step 276281.0 reused the compiler cache and passed with unchanged inputs and assertions.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Both templates matched the required 80-character prefix. Logged replies differed across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
