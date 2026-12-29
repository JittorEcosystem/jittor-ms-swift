# Qwen3-4B · CUDA L1 / L2

`tests/test_align/test_template/test_llm.py::test_qwen3` · [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py#L47-L52) · [JSON](cuda-unit-317143.json) · [257281.0](a-qwen3-greedy-reference-20261212.md) · [278082.0](a-astra2-qwen3-4b-profile-20261219.md)

原生 257281.0 与固定版候选 317143.0 分别使用 qh04 的单张 RTX 4090。原生 JUnit 通过，原作业因当时的候选比较失败退出 21，仅复用原生阶段。候选 316925.0 在重编 FlashAttention 时超时。317143.0 按摘要只读加载两份既有扩展，使用原 SDPA 接口。两次执行实际加载的四个库各只有一个实例，摘要一致。候选耗时 792 秒，显存采样峰值 8200 MiB，包含编译开销。

Qwen/Qwen3-4B 修订版 2c54d5a，BF16，Transformers 4.56.2。Swift 和 Jinja 在无前向钩子及逐步采集两次运行中均通过原响应相等断言，回退为零。四次贪心生成分别为 10、67、10、67 步。实际输入、前缀和生成序列一致，23,398,144 个有限分数逐位相等。399 个参数完全一致。唯一缓冲区 inv_freq 仅索引 37 相差 2.9103830456733704e-11，小于预设 FP32 绝对容差 1e-5。未改初始化器。L1 和 L2 通过。该用例仅推理，无训练、反向或性能断言，L3 和 L4 不适用。

原比较器中的 fa1a497 是历史合同字段。实际 core 与 compat 由固定提交 ece4bfbc0 同树构建，安装文件、运行路径及加载库另行核验。历史修复配置保留，官方节点只计一次。
