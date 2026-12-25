# 主机 L1 验证记录

Jittor 兼容层在 CPU 上离线运行原始 pytest 用例。只在本地解析已缓存的输入文件。原测试源码和断言保持不变，准备、调用、清理均通过，退出码为 0。仅记录主机 L1，独立原生对照待补。

[tests/general/test_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_template.py) · SHA256 `e5db9c12c0dab5a18c45497553b202aff1ea872a40500a80c05e72c0d048b8f2`

## host-df65e72080f1

JUnit SHA256 `df65e72080f1bbcf6ac8e53df90f15c7f11e73414e6a9fdeb72ab125366e4280`

JSONL SHA256 `f64d98f93f22ddec20d65be7fa848f0414f73324aa71fea5ed9f10c17c48aae7`

pytest · 1 passed · 13.472 s

- `tests/general/test_template.py::test_llm_dataset_map` · 使用 Qwen2-7B-Instruct 处理器与原始中文 Alpaca GPT-4 训练集。首次多进程通信失败，允许本地 Unix 套接字后离线复测通过。
