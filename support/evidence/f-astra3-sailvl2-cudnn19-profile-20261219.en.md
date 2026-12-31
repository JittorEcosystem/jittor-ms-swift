# SAIL-VL2-2B configuration check

`tests/test_align/test_template/test_vision.py::test_sailvl2` · [3a033d006](https://github.com/King-Wood-Shen/jittor/commit/3a033d006705f1bfb5c86ee92ca2910a63591057) · [JSON](f-astra3-sailvl2-cudnn19-profile-20261219.json)

Native step 278138.0 and Jittor step 278472.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.53.3. Sampled Jittor memory peaked at 6,660 MiB with zero fallbacks.

The official SAIL-VL2-2B image, prompt and text assertion are unchanged. Both runs use BF16 and math SDPA. Jittor scales both query and key, uses FP32 reduction for matrix multiplication and loads an isolated cuDNN 9.19.0.56. Runtime mappings confirm all eight cuDNN libraries. Earlier traces retain the first mismatches at generated tokens 47 or 60.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Required passage present in the reply. Logged replies differed across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
