# Qwen2-VL 部署修复配置

`tests/deploy/test_logprobs.py::test_vllm_vlm`

原生 313761.0 与候选 314030.0 均在 qh04 单张 RTX 4090 上通过原 pytest。候选耗时 270 秒，pytest 耗时 248.03 秒。两次 HTTP 请求均返回 200，每个输出位置都有 5 个候选对数概率。两端各输入 1504 个词元。非流式的 26 个词元全部相同。流式从第 7 个词元开始不同，原生 29 个，候选 27 个。仅功能通过，未通过 L2，未计入固定版验收。

候选使用 eager、Triton 解码注意力及 vLLM 的 QuickGELU 原生表达式。视频逐帧处理，保留完整帧注意力和全部输入。按 8192 行分块处理视觉 MLP 与旋转编码。同步回收未使用的缓存。位置写回使用上游 NumPy 逻辑生成 int64 数组。最大长度 32768、显存比例 0.9、原图、请求和断言不变。KV 容量 47296 个词元。两个工作进程启动检查通过，父进程结束时回退计数为 0。未记录工作进程退出时计数。

[JSON](cuda-unit-314030.json) · [216105a](https://github.com/JittorEcosystem/jittor-ms-swift/commit/216105a51a8ef769a1ef8c15f3666c16095abca8)
