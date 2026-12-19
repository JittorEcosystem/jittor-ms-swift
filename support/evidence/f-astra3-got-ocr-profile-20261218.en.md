# GOT-OCR HF supplemental configuration

`tests/test_align/test_template/test_vision.py::test_got_ocr_hf` · [e11e70293](https://github.com/King-Wood-Shen/jittor/commit/e11e702936553af9fe8a2b992e0e6b6ad942538f) · [JSON](f-astra3-got-ocr-profile-20261218.json)

Native Step 248066.0 was reused. Steps 275702.0 and 275719.0 failed on rank-three relative position interpolation. The fix implements linear interpolation with a singleton height. Step 275774.0 used Transformers 4.56.2 and verified eight model files and the original image. It retained the 128-token configuration and the original assertion on the first 200 characters. JUnit recorded one pass and zero skips. One RTX 4090 on qh04 peaked at 3728 MiB sampled, with zero fallbacks.

Observers recorded vision tensors and 128 logits steps during the original forward passes. Against 254981.0, 973 elements before patch embedding and 133242 elements after the first vision block exceeded tolerance (rtol and atol both 0.01). Processor versions differed. Full-model L2 remains open. The existing [D L1 record](d-got-ocr-hf-original-cuda-20261213.en.md) counts once.

[e06a804ad](https://github.com/King-Wood-Shen/jittor/commit/e06a804ad60bcccd259628efbe1d61558d44451d) · The Transformers 5.13.0 processor control 275834.0 passed the same assertion on one RTX 4090 on qh06, with a sampled peak of 3752 MiB and zero fallbacks. Against 254981.0, the patch input matched exactly. One element exceeded tolerance after projection. All first attention inputs were within tolerance. The attention and vision block outputs had 4760 and 105982 elements outside tolerance, respectively. This control adds no L1 or L2 count.

### CUDA 13 layer comparison

Native 279410.0 and Jittor 279411.0 used one RTX 4090 each and Transformers 5.13.0. Both verified the same eight model files and original image and passed the official 200-character check. Jittor recorded zero fallbacks. L1 is counted once.

The profile disables channels_last_activations, sets JITTOR_GOT_OCR_WELFORD=1 and restores BF16 after 1D linear interpolation. Both interpolation regression checks passed in 279367.0. The runs captured 145 arrays each. Layers 0 and 1 matched exactly. Layer 2 differed at 546 entries, including three outside tolerance. Its maximum absolute error was 0.0625. The top token matched for all 128 steps, but logits differed by up to 0.875. Full-model L2 remains unverified.

[92db65d59](https://github.com/King-Wood-Shen/jittor/commit/92db65d5924dc93498675303fd0eda58b6449108) · [JSON](f-astra3-got-ocr-profile-20261218.json)

### Global attention reduction in GOT-OCR

279465.0 isolated the first difference to softmax in layer 2. The same profile with JITTOR_GOT_OCR_SOFTMAX=1 enables ordered reduction only for ordinary CUDA FP32 softmax in inference with shape [12, 4096, 4096]. In 279675.0 the mismatch counts across 12 heads dropped from 1,974 for BF16 probabilities, 51 for context and 546 for layer 2 output to zero in each case.

279738.0 reused native reference 279410.0 and passed the original 200-character assertion with zero fallbacks. Each step used one RTX 4090. All 12 vision layer outputs matched exactly. The top token matched at all 128 steps. Logits exceeded the original tolerance at 126 steps with maximum absolute error 0.453125. Full-model L2 remains open.

[9a30e0d56](https://github.com/King-Wood-Shen/jittor/commit/9a30e0d568dca81e8244f9e9657c1244ddff9773) · [JSON](f-astra3-got-ocr-profile-20261218.json)
