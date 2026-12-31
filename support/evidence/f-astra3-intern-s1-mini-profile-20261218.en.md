# Intern-S1-mini configuration check

`tests/test_align/test_template/test_vision.py::test_interns1` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-intern-s1-mini-profile-20261218.json)

Native step 276181.0 and Jittor step 276401.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.55.4. Sampled Jittor memory peaked at 17,804 MiB with zero fallbacks.

Both backends ran the default template, Jinja and Hugging Face. The test overwrites the Jinja result before the assertion, which compares the default reply to `<think>` followed by the Hugging Face reply. Step 276035.0 encountered an image URL error and 276085.0 timed out in transfer. Steps 276257.0 and 276327.0 timed out during the initial run and FlashAttention compilation. Step 276401.0 reused cached objects, finished compilation and passed in 568.22 seconds of test time.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Both templates ran. The assertion compared the default reply with the HF reply prefixed by `<think>`. Logged replies matched across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
