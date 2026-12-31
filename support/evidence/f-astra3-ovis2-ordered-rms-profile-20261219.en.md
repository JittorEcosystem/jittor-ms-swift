# Ovis2-2B configuration check

`tests/test_align/test_template/test_vision.py::test_ovis2` · [181850d81](https://github.com/King-Wood-Shen/jittor/commit/181850d81026c7dce3f2293cce24573d875deded) · [JSON](f-astra3-ovis2-ordered-rms-profile-20261219.json)

Native step 278141.0 and Jittor step 278701.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.46.2. Sampled Jittor memory peaked at 5,806 MiB with zero fallbacks.

The profile uses CUDA 13 and math SDPA for vision. Only `JITTOR_OVIS2_ORDERED_RMS=1` enables the ordered reduction for 1024-channel AIMv2 BF16 CUDA inference. Model files, weights and assertions are unchanged. Step 278503.0 verified 5,120 means. In 278590.0, 33 of 34 checkpoints matched exactly, including all 24 vision blocks. In 278604.0, the token head projection matched exactly. Normalization differed in 2,259 entries and final tokens in 2,099 entries with a maximum absolute difference of about 1.91 × 10⁻⁵.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Native qh04 and candidate qh06 each used one RTX 4090. All 532 Swift files matched ff512877 before and after the runs. The test file also matched. The [candidate receipt](ovis2-received-278701.json) matches the native 14-file manifest, revision and model. Both used the same cat.png and math SDPA and passed the original 200-character prefix check. Count this profile once. The visual head differences above remain recorded. The [operator comparison](ovis2-head-319031.json) is separate. No model L2, training or performance credit.
