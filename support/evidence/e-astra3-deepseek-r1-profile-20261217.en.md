# DeepSeek-R1-Distill repaired profile

`tests/test_align/test_template/test_llm.py::test_deepseek_r1_distill` · `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` · [94d6e214](https://github.com/King-Wood-Shen/ms-swift/commit/94d6e214780fc87483203d66a5541e1ce52aabaf)

Jittor passed step 274291.0 on one RTX 4090 at cscg-qh09. The default and Jinja templates each ran two turns and returned equal second replies. The test file, seed 42, temperature 0 and 128-token limit were unchanged. The plugin supplied main-entry imports and hash-verified offline assets. Of 532 Swift files checked before and after execution, only `swift/template/base.py` differed from ff512877. Fallback remained zero.

A stale source digest in the offline plugin stopped 273882.1. After correcting the digest, 273956.0 failed equality with two extra newlines in Jinja history. The Swift change trims only leading newlines after the reasoning block in DeepSeek R1 history.

Historical PyTorch step 249432.0 used a different source tree and serves only as context. This functional result is separate from pinned coverage and establishes neither cross-backend numerical parity nor performance. See [device, receipts and original failure digests](e-astra3-deepseek-r1-profile-20261217.json).
