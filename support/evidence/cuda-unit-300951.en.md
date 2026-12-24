# deepseek-ai/DeepSeek-OCR · CUDA L1 · 2026-12-24

[`tests/test_align/test_vllm_vlm.py::test_deepseek_ocr`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

The adapter serialized contiguous tensors as bytes to avoid interpreting a dtype as a shape.

One RTX 4090 ran the original assertion in Step `300951.0` (exit 0). JUnit recorded one pass, no failures, errors or skips. The worker reported 3,336,106,240 parameters as Jittor Vars on cuda:0. Parent and worker fallback counts were zero. This verifies execution in the recorded environment only. Numerical parity and performance remain unverified.

- Model revision `99e7e2063f5efd86e50e69c41d37f53b1438caad`
- Image SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`
- JUnit SHA256 `055020bc8a3d3f69a142057c5db76fe3847b43bcd9714b587b2914d3d9be7d5d`
- Receipt SHA256 `2d95e315bb75476742cd3390d65db85b1bc0558efe53b41947ee8e5848767dfc`
- Worker evidence SHA256 `0af18c8689ce69beefd429c1d55ae63265b8c3bf66bc4ef29c27a655d35c6579`
