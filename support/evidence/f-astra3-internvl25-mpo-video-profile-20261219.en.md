# InternVL2_5-1B-MPO configuration check

`tests/test_align/test_template/test_video.py::test_internvl2_5_mpo` · [8f5eb88d2](https://github.com/King-Wood-Shen/jittor/commit/8f5eb88d2c51c84e08aeb154c9071403cadaa96b) · [JSON](f-astra3-internvl25-mpo-video-profile-20261219.json)

Native step 253557.0 and Jittor step 278951.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.46.3. Sampled Jittor memory peaked at 3,182 MiB with zero fallbacks.

Native step 253557.0 used pytest import support with identical syntax trees for all 26 functions in ff512877. Jittor used the original test file and verified all 637 parameters against the checkpoint. The same 15 runtime files and video were verified. Both runs generated the same 71 token IDs. Step 278686.0 stopped at token 60. Steps 278775.0 and 278873.0 isolated the first divergence to the second MLP projection in vision block zero. Enabling BF16 reduction eliminated all 281,228 differences in that probe. The passing run used cuDNN 9.19, disabled vision FlashAttention and eager language attention. The initial fallback count is inferred from a zero cumulative count at process exit.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.
