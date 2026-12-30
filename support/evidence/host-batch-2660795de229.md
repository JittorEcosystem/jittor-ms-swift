# 主机 L1 验证记录

Jittor 兼容层在 CPU 上离线运行原始 pytest 用例。只在本地解析已缓存的输入文件。原测试源码和断言保持不变，准备、调用、清理均通过，退出码为 0。仅记录主机 L1，独立原生对照待补。

[tests/general/test_dataset.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_dataset.py) · SHA256 `1ab67b752b2d9ceb4b2b6437b84db39c84271b3fd4113f7c7f717e66a1fa39cf`

## host-2660795de229

JUnit SHA256 `2660795de229ce335d21702c73c886161160fa2495db07efac0ebe7776a8959c`

JSONL SHA256 `63e039b9e78afa092eb88be141b592b4daf2bcc42ad98874b663060134f686cf`

pytest · 2 passed · 17.101 s

- `tests/general/test_dataset.py::test_kto` · 使用原始 KTO 数据的两个 Parquet 分片。

- `tests/general/test_dataset.py::test_cls` · 使用 HC3-Chinese 的 baike 子集，保留官方数据预处理。
