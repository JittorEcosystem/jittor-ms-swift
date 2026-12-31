# gemma-4-E2B-it configuration check

`tests/test_align/test_template/test_vision.py::test_gemma4` · [005ea2da8](https://github.com/King-Wood-Shen/jittor/commit/005ea2da8faf479fc35b4fd2ef6f0c24eb620bc8) · [JSON](f-astra3-gemma4-vision-profile-20261218.json)

Native step 276674.0 and Jittor step 277336.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 5.13.0. Sampled Jittor memory peaked at 10,500 MiB with zero fallbacks.

Jittor 005ea2da8 supports meta scalar operations, cloning and concatenation during RoPE initialization and implements torch._check_with for caller-selected exceptions. Step 277228.0 verified 64- and 256-dimensional BF16 FlashAttention CUDA kernels. The official node generates and prints one image description without a text assertion or Jinja switch. Both runs generated 128 tokens. The first difference was token 33, native 21549 and Jittor 3538. This check covers inference execution only.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Printed kitten description without an equality assertion. Logged replies differed across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
