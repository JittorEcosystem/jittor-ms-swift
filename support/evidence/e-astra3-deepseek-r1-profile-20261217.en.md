# DeepSeek-R1-Distill repaired profile

`tests/test_align/test_template/test_llm.py::test_deepseek_r1_distill` · `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` · [94d6e214](https://github.com/King-Wood-Shen/ms-swift/commit/94d6e214780fc87483203d66a5541e1ce52aabaf)

Jittor passed step 274291.0 on one RTX 4090 at cscg-qh09. The default and Jinja templates each ran two turns and returned equal second replies. The test file, seed 42, temperature 0 and 128-token limit were unchanged. The plugin supplied main-entry imports and hash-verified offline assets. Of 532 Swift files checked before and after execution, only `swift/template/base.py` differed from ff512877. Fallback remained zero.

A stale source digest in the offline plugin stopped 273882.1. After correcting the digest, 273956.0 failed equality with two extra newlines in Jinja history. The Swift change trims only leading newlines after the reasoning block in DeepSeek R1 history.

The [original record](e-astra3-deepseek-r1-profile-20261217.json) lists 249432.0 from a different source tree for historical context. The [paired result](deepseek-r1-distill-327121.json) uses the independent native PyTorch phase of 306558.0 on qh10. This phase passed the assertion and saved every score before the old candidate exceeded tolerance. The overall job remains failed. Verification covered the archive digest and each array’s digest, shape and finiteness.

Step 327121.0 ran only the candidate comparison on one RTX 4090 on qh07 with the same ten checkpoint files, repaired template, Transformers 4.56.2 and BF16. With strict math, SDPA used the official Jittor FlashAttention implementation 8,680 times with zero fallback. All 340 parameter and buffer entries agreed. The two turns per template produced 27, 128, 27 and 128 steps with matching inputs and replies. Both greeted the user and noted the missing image before the second response reached the original token limit. Each step covered all 151,936 scores at the last position. All 47,100,160 values were finite. With the original absolute and relative tolerances of 0.01 each, maximum absolute error was zero.

Acceptance covers template behavior and L2 under this repaired configuration. Training, recovery and performance testing do not apply. The candidate comparison took 82 seconds. No speed comparison is claimed.
