# GOT-OCR HF supplemental configuration

`tests/test_align/test_template/test_vision.py::test_got_ocr_hf` · [e11e70293](https://github.com/King-Wood-Shen/jittor/commit/e11e702936553af9fe8a2b992e0e6b6ad942538f) · [JSON](f-astra3-got-ocr-profile-20261218.json)

Native Step 248066.0 was reused. Steps 275702.0 and 275719.0 failed on rank-three relative position interpolation. The fix implements linear interpolation with a singleton height. Step 275774.0 used Transformers 4.56.2 and verified eight model files and the original image. It retained the 128-token configuration and the original assertion on the first 200 characters. JUnit recorded one pass and zero skips. One RTX 4090 on qh04 peaked at 3728 MiB sampled, with zero fallbacks.

Observers recorded vision tensors and 128 logits steps during the original forward passes. Against 254981.0, 973 elements before patch embedding and 133242 elements after the first vision block exceeded tolerance (rtol and atol both 0.01). Processor versions differed. Full-model L2 remains open. The existing [D L1 record](d-got-ocr-hf-original-cuda-20261213.en.md) counts once.
