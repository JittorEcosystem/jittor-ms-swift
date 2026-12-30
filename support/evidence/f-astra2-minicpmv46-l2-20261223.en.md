# MiniCPM-V 4.6 image description · configured CUDA L2

Native Step 281061.0 (PyTorch 2.13.0+cu130, JUnit 19.350 s) and candidate Step 291034.0 (Jittor, JUnit 41.367 s) each used one RTX 4090 on qh04. Both passed the original assertion with no failures, errors or skips. Both used Transformers 5.7.0, the same eight model files, COCO image and original prompt.

Swift and Jinja each used 231 input positions. The input IDs, preprocessing results, replies and all 128 generated token IDs matched across backends. Each template contributed 128 × 248,094 finite scores. All 63,512,064 scores matched exactly with zero maximum absolute error. Both absolute and relative tolerances were 0.01.

Single-row decoding uses RMSNorm at width 1024. Steps 290707.0 and 290708.0 reproduced identical inputs and weights at step 11 with only output index 530 differing. The candidate used 256 threads to sum groups of four elements before reducing across the block. Step 290826.0 matched native Step 290677.0 for eleven steps before the full official test confirmed both templates.

The isolated candidate retained FP32 convolution, chunked scans, gated normalization and recurrent reduction during decoding. It recorded 36 chunked calls, 3,322 attention hits and zero backend fallbacks. This result covers only this image request and isolated configuration. It does not establish default installation behavior.

`tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [JSON](f-astra2-minicpmv46-l2-20261223.json) · [L1](f-astra2-minicpmv46-image-20261219.en.md)

## Same-GPU performance measurement

PyTorch 2.13.0+cu130 `291215.0` · Jittor `291215.1` · cscg-qh04 · Transformers 5.7.0

Both backends used the same RTX 4090 and passed the original assertion. Each request was copied and seeded with 42. CUDA was synchronized before and after inference. Each template ran twice for warmup and five times for measurement. The table reports median latency and the highest framework allocation peak. All 28 replies matched the L2 reference.

| Template | Native s | Candidate s | Latency ratio | Native bytes | Candidate bytes | Peak ratio |
|---|---:|---:|---:|---:|---:|---:|
| swift | 3.969704 | 14.252552 | 3.590331 | 2746619904 | 2737868800 | 0.996814 |
| jinja | 3.670310 | 14.463304 | 3.940622 | 2746619904 | 2737868800 | 0.996814 |

The candidate used `CUDA_LAUNCH_BLOCKING=1` with zero backend fallbacks and unchanged extension hashes. Both peak ratios were within the 2× limit, but both latency ratios exceeded the 3× limit. This measurement did not pass L4.

[JSON](f-astra2-minicpmv46-timing-291215.json) · [CUDA replay](https://github.com/JittorEcosystem/jittor-ms-swift/tree/119a00f1bc75d199d7ca86d7ac2df15d6858d4ca/support/replay/astra2_minicpmv46)

The subsequent same-GPU L4 run passed with the persistent resize worker. [Same-GPU L4 measurements](f-astra2-minicpmv46-l4-20261223.en.md)
