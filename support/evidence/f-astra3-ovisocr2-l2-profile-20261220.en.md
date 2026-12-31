# OvisOCR2 · L2

`tests/test_align/test_template/test_vision.py::test_ovis_ocr2`

Native 280243.0 and Jittor 280810.0 each used one RTX 4090 and passed the original full-text assertion. Both visibility settings resolved to the allocated UUID within each step. The ten model files, image and 933 input IDs matched. All 24 prefill layer outputs and 226 logits arrays matched in shape, dtype and SHA-256. Absolute and relative tolerances remained 0.01. The cumulative fallback count ended at zero, implying zero at entry.

The vision profile in 280211.0 still exceeded tolerance. The OvisOCR2 inference profile aligns RMS normalization, convolution, gated delta arithmetic and attention split selection. Prefill matched in 280780.0 and 280796.0 but token 12 changed a coordinate. Immediate reads in 280792.0 altered the candidate. Deferred reads in 280804.0 reproduced both runs and exposed a single recurrent output difference in layer 7.
The four-warp reduction order matched all 12 sums in 280807.0. Its cache snapshot was taken after the update. The actual cached decode in 280809.0 matched across all 24 layers. This separate profile leaves the fixed baseline and L1 count unchanged.

`CUDA 13, BF16, JITTOR_OVISOCR2_LANGUAGE=1, JITTOR_OVISOCR2_CUDA_LINSPACE=1, JITTOR_GOT_OCR_WELFORD=1, JITTOR_FLASH_ATTN_JITTOR=1, JITTOR_FLASH_ATTN_DIRECT_PACKED=1`

[ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [2d17831e2](https://github.com/King-Wood-Shen/jittor/commit/2d17831e2c0929b88297926e83b6c683bde31ea4) · [JSON](f-astra3-ovisocr2-l2-profile-20261220.json) · [L1](f-astra3-ovisocr2-profile-20261220.en.md)

## CUDA v2 review of the recorded configuration

Acceptance covers only this configuration. Native 280243.0 on qh04 and candidate 280810.0 on qh13 each used one RTX 4090. Both launch scripts compared the test file against ff512877 with Git before pytest. All four assertions remained intact, covering model type, template type, disabled thinking and the entire reply. The historical Swift checkout was 5562a754. This evidence makes no default installation claim.

The [input and decoding review](ovisocr2-template-inputs-20261230.json) covers four files differing from the pin. The two InternVL registration changes do not select OvisOCR2. Path normalization preserves the model ID because it has no trailing slash or triple underscore. The image uses Qwen3_5Template v3, so neither the v2.5 video metadata branch nor the v2 position removal condition applies. Both offline pinned processors reproduced the inputs and decoded all 480 characters from the recorded IDs. Both first stopped at token 226.

[Independent load checks](ocr-load-315536.json) 315538.0 and 315538.1 matched 473 parameters and three buffers. The [archived CUDA runs](ocr-archive.json) matched all 79,049,728 finite values per side. L1 and L2 count once. L3 and L4 do not apply because the test has no training, recovery or performance target and makes no performance claim.
