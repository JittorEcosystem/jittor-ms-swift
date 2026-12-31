# llava-v1.6-mistral-7b-hf configuration check

`tests/test_align/test_template/test_vision.py::test_llava_hf` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-llava-hf-profile-20261218.json)

Native step 276791.0 and Jittor step 277165.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.56.2. Sampled Jittor memory peaked at 15,722 MiB with zero fallbacks.

The default and Jinja templates each run a greeting followed by a question about an image. Both backends independently passed the original exact reply equality check. After cold builds timed out, step 277116.0 verified the 128- and 64-dimensional FP16 FlashAttention kernels on CUDA. The official run retained the original model precision, inputs and assertion.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Matching 26-character template replies. Logged replies matched across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
