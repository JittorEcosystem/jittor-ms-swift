# MiniCPM-V-4 configuration check

`tests/test_align/test_template/test_vision.py::test_minicpmv` · [1a4528f8c](https://github.com/King-Wood-Shen/jittor/commit/1a4528f8c861879cacf85d27005316df5f27727c) · [JSON](f-astra3-minicpm-v-4-profile-20261218.json)

Native step 276115.0 and Jittor step 276631.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.55.4. Sampled Jittor memory peaked at 9,496 MiB with zero fallbacks.

The original single-image test checks exact equality of the first 100 response characters. The resampler needed DType and math exports from torch.nn.functional. After restoring those exports, preprocessing exposed missing CHW support in unfold. The fix adds a temporary batch dimension and removes it after unfolding. Step 276355.0 verified imports and 276435.0 checked all unfolded elements. The evidence records hashes of earlier failures and compilation timeouts. The final run reused compiled FlashAttention extensions and passed the unchanged assertion.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Matched the required 100-character prefix. Logged replies differed across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
