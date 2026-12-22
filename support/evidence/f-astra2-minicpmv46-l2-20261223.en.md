# MiniCPM-V 4.6 image description · configured CUDA L2

Native Step 281061.0 (PyTorch 2.13.0+cu130, JUnit 19.350 s) and candidate Step 291034.0 (Jittor, JUnit 41.367 s) each used one RTX 4090 on qh04. Both passed the original assertion with no failures, errors or skips. Both used Transformers 5.7.0, the same eight model files, COCO image and original prompt.

Swift and Jinja each used 231 input positions. The input IDs, preprocessing results, replies and all 128 generated token IDs matched across backends. Each template contributed 128 × 248,094 finite scores. All 63,512,064 scores matched exactly with zero maximum absolute error. Both absolute and relative tolerances were 0.01.

Single-row decoding uses RMSNorm at width 1024. Steps 290707.0 and 290708.0 reproduced identical inputs and weights at step 11 with only output index 530 differing. The candidate used 256 threads to sum groups of four elements before reducing across the block. Step 290826.0 matched native Step 290677.0 for eleven steps before the full official test confirmed both templates.

The isolated candidate retained FP32 convolution, chunked scans, gated normalization and recurrent reduction during decoding. It recorded 36 chunked calls, 3,322 attention hits and zero backend fallbacks. This result covers only this image request and isolated configuration. It does not establish default installation behavior or L4 performance.

`tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [JSON](f-astra2-minicpmv46-l2-20261223.json) · [L1](f-astra2-minicpmv46-image-20261219.en.md)
