# PaddlePaddle/PaddleOCR-VL · CUDA L1 · 2026-12-24

[`tests/test_align/test_vllm_vlm.py::test_paddleocr_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

隔离适配层使用 Q/K 切片和 spawn 工作进程。

Step `301155.0` 使用单张 RTX 4090，退出码为 0。JUnit 记录原测试通过 1 项，失败、错误、跳过均为 0。工作进程确认 905,601,648 个参数均为 cuda:0 上的 Jittor Var，父进程与工作进程均无回退。仅验证本配置可执行，数值对齐与性能尚未验收。

- Model revision `7be429b3f1190ec11211000b0f349f3268cfee40`
- Image SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`
- JUnit SHA256 `c71402c6679f1702b53b958cbe067ad15040029e1d04fa77c4a3ea06b579cfec`
- Receipt SHA256 `9cc4082dafc2f7c9f098c42e1522ebddf4bcad6d8461e395f3f517cc70163394`
- Worker evidence SHA256 `bc0f5b8b7b3249b9fa97c138d4666474601330606cf1dcbcbb9f023d5e22ed91`

## 原生功能对照 · 2026-12-26

Step `306565.0` 在 cscg-qh04 使用单张 RTX 4090，退出码为 `0:0`。原测试通过 1 项，失败、错误、跳过均为 0。原生工作进程确认 943,350,384 个 PyTorch 参数均在 cuda:0，未加载 Jittor。私有路径别名保留了 Swift 注册所需的原模型名，快照 16 个文件均已核验。

本次对照使用 PyTorch 2.9.1+cu128、vLLM 0.14.1 和 Transformers 4.57.3。此前的 Jittor 运行使用 vLLM 0.29.0 和 Transformers 5.13.0。官方测试仅打印响应，未断言内容。原生生成 30 个 token 后停止，Jittor 在相同文本后继续生成。两端参数计数也有差异。采集完成后的退出日志出现 NCCL 清理警告和引擎退出错误，工作进程回执有效，Slurm 正常结束。

[对照记录与 SHA-256 摘要](cuda-unit-301155-native.json)。本次不增加单测计数，不授予数值对齐或性能通过。
