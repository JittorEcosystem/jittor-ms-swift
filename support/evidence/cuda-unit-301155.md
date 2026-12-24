# PaddlePaddle/PaddleOCR-VL · CUDA L1 · 2026-12-24

[`tests/test_align/test_vllm_vlm.py::test_paddleocr_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

隔离适配层使用 Q/K 切片和 spawn 工作进程。

Step `301155.0` 使用单张 RTX 4090，退出码为 0。JUnit 记录原断言通过 1 项，失败、错误、跳过均为 0。工作进程确认 905,601,648 个参数均为 cuda:0 上的 Jittor Var，父进程与工作进程均无回退。仅验证本配置可执行，数值对齐与性能尚未验收。

- Model revision `7be429b3f1190ec11211000b0f349f3268cfee40`
- Image SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`
- JUnit SHA256 `c71402c6679f1702b53b958cbe067ad15040029e1d04fa77c4a3ea06b579cfec`
- Receipt SHA256 `9cc4082dafc2f7c9f098c42e1522ebddf4bcad6d8461e395f3f517cc70163394`
- Worker evidence SHA256 `bc0f5b8b7b3249b9fa97c138d4666474601330606cf1dcbcbb9f023d5e22ed91`
