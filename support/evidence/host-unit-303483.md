# 数据集加载 · 主机 L1 通过

[`tests/general/test_dataset.py::test_dataset_info`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_dataset.py#L72)

原测试使用 swift/self-cognition#500。离线读取固定原始 JSONL，解析出 108 行，再交由官方加载器处理。测试源码和断言保持不变。pytest 的准备、调用和清理均通过，JUnit 1 项通过，无失败、错误或跳过。Slurm Step 303483.0 正常退出。独立的 PyTorch 2.11.0 主机环境在隐藏 CUDA 设备后，用相同测试源码和输入文件运行通过，pytest 退出码为 0，JUnit 记录 1 项通过。复核两端 execution.json 和 JUnit 摘要后，按原例计入主机功能验收。固定源码的 _test_dataset 仅调用 load_dataset 并访问返回值的第 0、1 项，无跨端逐行比较、训练或性能断言。未验证逐条输出等价，不计入 CUDA。

| 2026-12-25 | SHA256 |
|---|---|
| test_dataset.py | `1ab67b752b2d9ceb4b2b6437b84db39c84271b3fd4113f7c7f717e66a1fa39cf` |
| self_cognition.jsonl | `e7b66784f02361cfa0ad4635dae12c0f810d197c22ac89a4b7837195dc4b7b23` |
| junit.xml | `33df50fbd2f52e1b40a3eda1654fe581c0a4a5f3c3f9811e5c3c4e6b51f926af` |
| execution.json | `980d12f652d0187c9f0372c7c5a64fb22c77c04bf07ce5226935f05c35b8c849` |
| PyTorch junit.xml | `19bd8535bdd0fa33981414d003853307fcf0834e3eb27d5e5bbb22df05afd9b3` |
| PyTorch execution.json | `fbcdfa93861a20acb96c401a69591944cc502bab49c7a2b0d882975222ea065e` |
