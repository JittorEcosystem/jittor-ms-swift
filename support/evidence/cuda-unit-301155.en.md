# PaddlePaddle/PaddleOCR-VL · CUDA L1 · 2026-12-24

[`tests/test_align/test_vllm_vlm.py::test_paddleocr_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

The isolated adapter used Q/K slices and spawned workers.

One RTX 4090 ran the original test in Step `301155.0` (exit 0). JUnit recorded one pass, no failures, errors or skips. The worker reported 905,601,648 parameters as Jittor Vars on cuda:0. Parent and worker fallback counts were zero. This verifies execution in the recorded environment only. Numerical parity and performance remain unverified.

- Model revision `7be429b3f1190ec11211000b0f349f3268cfee40`
- Image SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`
- JUnit SHA256 `c71402c6679f1702b53b958cbe067ad15040029e1d04fa77c4a3ea06b579cfec`
- Receipt SHA256 `9cc4082dafc2f7c9f098c42e1522ebddf4bcad6d8461e395f3f517cc70163394`
- Worker evidence SHA256 `bc0f5b8b7b3249b9fa97c138d4666474601330606cf1dcbcbb9f023d5e22ed91`

## Native functional control · 2026-12-26

Step `306565.0` completed on cscg-qh04 with one RTX 4090 and exit status `0:0`. The unchanged test passed once with no failures, errors or skips. The native worker reported 943,350,384 PyTorch parameters on cuda:0 without loading Jittor. A private alias preserved the original model name for Swift registration. All 16 snapshot files were verified.

PyTorch 2.9.1+cu128, vLLM 0.14.1 and Transformers 4.57.3 were used for this control. The earlier Jittor run used vLLM 0.29.0 and Transformers 5.13.0. The official test prints the response without asserting its content. The native response stopped after 30 tokens. The Jittor response continued beyond that text. The parameter counts differ as well. After evidence collection, shutdown logged an NCCL cleanup warning and an engine exit error. Both the worker receipt and Slurm exit status were successful.

[Control record and SHA-256 hashes](cuda-unit-301155-native.json). This adds no unit count, numerical alignment or performance credit.
