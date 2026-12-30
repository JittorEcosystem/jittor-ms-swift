# OvisOCR2 · CUDA

`tests/test_align/test_template/test_vision.py::test_ovis_ocr2`

269277.0 and 280211.0 each used one RTX 4090 and passed the original model, template and full-text assertions. The same image and 933 input IDs were verified. The candidate saw one identical UUID in both visibility checks. The cumulative fallback counter ended at zero, implying zero at entry. This configuration adds no L1 count.

The isolated profile restores the vision rotary buffer after loading, uses the native coordinate and normalization reduction order, and evaluates tanh GELU in FP32 before casting to BF16. The unpacked path failed during grouped-query decoding in 280090.0. Probe 280121.0 reproduced that error and matched native single-token output using the packed path.

All 22 first-block attention and seven vision stage checkpoints matched in shape, dtype and FP32 value digest. Both sides chose token 19479 at step one. Of 248,320 logits, 113,212 exceeded the original absolute and relative tolerances of 0.01. Maximum absolute error was 0.15625. Only first-step logits were recorded. Full-model L2 remains open.

`CUDA 13, BF16, cuDNN 9.19, JITTOR_OVISOCR2_CUDA_LINSPACE=1, JITTOR_GOT_OCR_WELFORD=1, JITTOR_FLASH_ATTN_DIRECT_PACKED=1, JITTOR_FLASH_ATTN_HEAD_DIMS=64,256`

[a8924104d](https://github.com/King-Wood-Shen/jittor/commit/a8924104d45e9177ca49243f94ea5fb9b3664bde) · [JSON](f-astra3-ovisocr2-profile-20261220.json) · [L1](d-ovisocr2-original-cuda-20261213.en.md)
