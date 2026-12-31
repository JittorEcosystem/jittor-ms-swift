# DeepSeek-OCR configuration check

`tests/test_align/test_template/test_vision.py::test_deepseek_ocr` · [e11e70293](https://github.com/King-Wood-Shen/jittor/commit/e11e702936553af9fe8a2b992e0e6b6ad942538f) · [JSON](f-astra3-deepseek-ocr-profile-20261219.json)

Native step 274299.0 and Jittor step 277991.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.46.3. Sampled Jittor memory peaked at 8,964 MiB with zero fallbacks.

The original image, FlashAttention 2, 256-token limit and full OCR text equality assertion were preserved. All 13 model files matched for snapshot 99e7e206. Jittor e11e70293 fixes 1D linear interpolation with explicit output length on a rank-three input. The eight interpolation regression checks had passed earlier. Step 277981.0 verified the 64- and 128-dimensional BF16 kernels before the official test reused the compiled extensions. Both responses matched the full expected text.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Both runs used one RTX 4090 on qh04. All 532 Swift files matched ff512877 before and after each run. The test file also matched. Logs, JUnit and official receipts confirm BF16 and FlashAttention 2 with all 420 characters matching the original assertion. Count this configuration once. Both loaders reported position_ids initialization. Offline checks found positions 0 through 256. The CUDA position table and full sequence scores were unavailable. No L2, training or performance credit.
