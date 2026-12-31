# LLaVA-OneVision-1.5-4B-Instruct configuration check

`tests/test_align/test_template/test_vision.py::test_llava_onevision1_5` · [d389a4cef](https://github.com/King-Wood-Shen/jittor/commit/d389a4cef7573c123f54c3fed094b8c79652ab9c) · [JSON](f-astra3-llava-onevision-15-profile-20261218.json)

Native step 276302.0 and Jittor step 276722.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.56.2. Sampled Jittor memory peaked at 15,540 MiB with zero fallbacks.

The official test uses demo.jpeg and requires identical full responses from the default and Jinja templates. Assigning a [1, D] class token to a [D] row in the vision encoder failed in isolation on 276436.0. Handling the leading singleton dimension during assignment passed the CUDA regression on 276446.0. Earlier failures and compilation timeouts are recorded. Step 276722.0 reused the extension cache, completed both generations and passed the original assertion.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Matching 605-character template replies. Logged replies matched across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
