# 主机 L1 验证记录

Jittor 兼容层在 CPU 上离线运行原始 pytest 用例。只在本地解析已缓存的输入文件。原测试源码和断言保持不变，准备、调用、清理均通过，退出码为 0。仅记录主机 L1，独立原生对照待补。

[tests/general/test_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_template.py) · SHA256 `e5db9c12c0dab5a18c45497553b202aff1ea872a40500a80c05e72c0d048b8f2`

## host-18ff22f1152a

JUnit SHA256 `18ff22f1152add29ad50fb69a2a9969dc02e8308534a17528f8575dfc513dbb1`

JSONL SHA256 `23d79afc1addc7c06c3e2b77e2fb73edaa368bfec18ace518274e165a74954e9`

pytest · 1 passed · 11.973 s

- `tests/general/test_template.py::test_mllm` · 使用 Qwen2-VL-7B-Instruct 处理器，按原图片 URL 返回缓存的 cat.png 原始字节。
