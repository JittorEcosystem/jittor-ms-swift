# 主机 L1 验证记录

Jittor 兼容层在 CPU 上离线运行原始 pytest 用例。只在本地解析已缓存的输入文件。原测试源码和断言保持不变，准备、调用、清理均通过，退出码为 0。仅记录主机 L1，独立原生对照待补。

[tests/general/test_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_template.py) · SHA256 `e5db9c12c0dab5a18c45497553b202aff1ea872a40500a80c05e72c0d048b8f2`

## host-ec72f231844e

JUnit SHA256 `ec72f231844e3a0ae522154da0f7e7c0d4d7c0ee277243580710e9c939d2c0bd`

JSONL SHA256 `f62767872964896613d720902f727bcb24ef6cbfa94674ac74d327465fbe14eb`

pytest · 1 passed · 0.469 s

- `tests/general/test_template.py::test_template` · 使用 Qwen2-7B-Instruct 处理器验证对话模板编码。
