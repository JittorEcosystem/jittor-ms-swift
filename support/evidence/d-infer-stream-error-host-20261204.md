# D 组推理流错误主机行为 / D group inference stream error host behavior

固定上游 / Pinned upstream: [MS-Swift 4.5.2, ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

| 原官方 node ID / Original official node ID | 独立 PyTorch / Independent PyTorch | Jittor CPU | 范围 / Scope |
|---|---|---|---|
| `tests/infer/test_infer_engine.py::TestInferEngine::test_stream_error_ends_iteration_in_non_strict_mode` | 通过 / Passed | setup、call、teardown 均通过 / Passed | 主机异常处理 / Host exception handling |
| `tests/infer/test_infer_engine.py::TestInferEngine::test_stream_error_is_raised_in_strict_mode` | 通过 / Passed | setup、call、teardown 均通过 / Passed | 主机异常处理 / Host exception handling |

这两条是同一冻结 11 节点原官方批次中归 D 组所有的两个节点，均使用未改动的 [原测试源码](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine.py)。候选运行记录的设备为 CPU，父进程 fallback 计数为 0→0；独立 PyTorch 的对应原节点也通过。批次曾获得 GPU 资源，但这两条断言只覆盖主机异常和迭代控制流，不产生 CUDA 计算信用。数值张量 L2、训练或恢复 L3、CUDA 性能 L4 对这两条原断言均不适用。

These two D-owned nodes are a subset of one frozen 11-node original official batch. Both passed unchanged original assertions under independent PyTorch and Jittor CPU. The candidate recorded CPU execution and parent-process fallback 0→0. A GPU allocation for the batch does not establish CUDA execution for these host control-flow assertions. Numerical tensor L2, training or resume L3, and CUDA performance L4 do not apply to these two nodes.

原始 JUnit、运行日志与内部哈希保存在仓外；此页仅公开已审字段。其他 D 组节点按各自原例与适用等级单独验收。

Raw JUnit, logs, and internal hashes remain outside this repository. Other D-owned nodes require their own original-test and applicable-level evidence.
