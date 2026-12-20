# MiniCPM-o 2.6 · Configured CUDA L2

`tests/test_align/test_template/test_vision.py::test_minicpmo` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

ModelScope `e6da914adef31de63b70309b86d851c222640efa` · Transformers 4.51.3

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.13.0+cu130 · 280710.0 | cscg-qh04 · 1 × RTX 4090 | 18.906 | `bc147f299beefb333c2749441e344c290506a745081c53e31c0d68254b98402b` |
| [Jittor](https://github.com/King-Wood-Shen/jittor/commit/8c6f3d71f9f818532ee0aa8b453d0acd9e20e790) · 281028.0 | cscg-qh04 · 1 × RTX 4090 | 37.138 | `5b02a43b49ccc38657b98373952e9f2e4460e0964f56bc19522bda1e47f0585c` |

Both Steps verified the same 41 model files. Swift and Jinja each read cat.png followed by animal.png, used 722 input positions and generated 67 tokens. Both passed the original literal assertion. Input IDs, input embedding digests, generated tokens and replies matched across engines. All 134 last-position BF16 vocabulary vectors matched exactly after FP32 conversion. All 20,327,800 values were finite with zero violations at the original absolute and relative tolerances of 0.01.

Step 280665.0 stopped before inference due to missing files. Job 280718 stopped before its Step. Candidate 280736.0 passed the reply assertion but differed in embeddings and scores. Its parent failed the extension integrity check. Steps 280948.0 and 280965.0 traced the first difference to the resampler after the visual encoder. Step 281009.0 aligned the width-3,584 BF16 LayerNorm outputs using Welford reduction. Step 281011.0 isolated the effect of rounding the strided BF16 matrix product before bias addition. Step 281015.0 matched all 24 resampler checkpoints with both changes.

The candidate used a private Transformers subclass check, cuBLAS 12.4.5.8 and cuDNN 9.19. Both FlashAttention extensions and all 17 build records retained their hashes. The run logged 3,752 attention hits, no misses and zero backend fallbacks. This check covers prediction scores for the two-image request only. Pinned baseline acceptance and performance remain unchanged.

[JSON](f-astra2-minicpmo-image-l2-20261220.json) · [L1](f-astra2-minicpmo-image-20261219.en.md)
