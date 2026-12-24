# deepseek-ai/DeepSeek-OCR · CUDA L1 · 2026-12-24

[`tests/test_align/test_vllm_vlm.py::test_deepseek_ocr`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

适配层将连续张量转为字节视图，避免将 dtype 误解析为形状。

Step `300951.0` 使用单张 RTX 4090，退出码为 0。JUnit 记录原断言通过 1 项，失败、错误、跳过均为 0。工作进程确认 3,336,106,240 个参数均为 cuda:0 上的 Jittor Var，父进程与工作进程均无回退。仅验证本配置可执行，数值对齐与性能尚未验收。

- Model revision `99e7e2063f5efd86e50e69c41d37f53b1438caad`
- Image SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`
- JUnit SHA256 `055020bc8a3d3f69a142057c5db76fe3847b43bcd9714b587b2914d3d9be7d5d`
- Receipt SHA256 `2d95e315bb75476742cd3390d65db85b1bc0558efe53b41947ee8e5848767dfc`
- Worker evidence SHA256 `0af18c8689ce69beefd429c1d55ae63265b8c3bf66bc4ef29c27a655d35c6579`
