# GOT-OCR HF · L2

`tests/test_align/test_template/test_vision.py::test_got_ocr_hf`

Native 279410.0 and Jittor 280049.0 each used one RTX 4090. Both passed the original 200-character assertion with the same eight model files and image. Both visibility settings exposed the same single UUID within each step. The cumulative fallback count ended at zero, implying zero at entry. The unchanged comparator checked shape, dtype and SHA-256 for all 145 arrays. All matched exactly, including 12 vision layer outputs and 128 logits arrays. Absolute and relative tolerances remained 0.01.

279738.0 matched the vision layers but exceeded logits tolerance. After a probe syntax error in 279762.0, 279787.0 found 77 mismatches at the first neck normalization. In 279813.0 Welford reduction at width 256 and channels-last activations scoped to the neck and projector matched all seven checkpoints. 279851.0 confirmed both output hashes, with 107,279 first-step logits entries still outside tolerance.

The native component in 279920.0 reproduced its first step. Direct candidate loading failed on a meta tensor. 279957.0 used the original engine and reproduced the candidate. 279967.0 reduced the discrepancy. In 280021.0 rotary queries and keys matched but 3,816 context values differed starting at position 129. Disabling the direct packed path restored automatic split selection. All 63 first-step checks matched in 280037.0. This separate inference profile leaves the fixed baseline and L1 count unchanged.

`Transformers 5.13.0, CUDA 13, BF16, JITTOR_GOT_OCR_WELFORD=1, JITTOR_GOT_OCR_SOFTMAX=1, JITTOR_FLASH_ATTN_JITTOR=1, JITTOR_FLASH_ATTN_DIRECT_PACKED=0`

[ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [bcc7828ff](https://github.com/King-Wood-Shen/jittor/commit/bcc7828ff8401036f6acbc7f6ff5e09319bf7c5f) · [JSON](f-astra3-got-ocr-l2-profile-20261220.json) · [L1](f-astra3-got-ocr-profile-20261218.en.md)

## CUDA v2 review

Each original pytest run used one RTX 4090 on qh04. Dataset paths in both logs point to the same separate Swift copy. At review time all 532 Swift files and the test file in that copy matched ff512877. The 289 input IDs, 128 generated IDs and 217-character replies matched. The test asserts only the first 200 characters.

The [archive review](ocr-archive.json) verified 74,150,400 finite, matching values per side, including 19,438,080 scores. [Load checks](ocr-load-315536.json) 315536.0 and 315536.1 matched 471 parameters and two buffers on the same RTX 4090 on qh04 with zero candidate fallbacks. L1 and L2 apply only to the configuration above. The interpolation failure in 275719.0 and projection discrepancy in 275834.0 remain recorded. No training, recovery or performance target or claim applies, so L3 and L4 are inapplicable.
