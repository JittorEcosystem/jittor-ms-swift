# D 组原官方单测：推理流错误主机行为

固定范围：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的 D 组原官方节点。本页只登记下面两条已验收的 CPU 主机控制流断言；[公开支持证据](../support/evidence/d-infer-stream-error-host-20261204.md)保留同一范围说明。

| 原 node ID | 独立 PyTorch 原例 | Jittor CPU 原例 | 适用等级 |
|---|---|---|---|
| `tests/infer/test_infer_engine.py::TestInferEngine::test_stream_error_ends_iteration_in_non_strict_mode` | 通过 | setup、call、teardown 通过 | 原 CPU 行为通过；数值张量 L2、训练恢复 L3、CUDA L4 不适用 |
| `tests/infer/test_infer_engine.py::TestInferEngine::test_stream_error_is_raised_in_strict_mode` | 通过 | setup、call、teardown 通过 | 原 CPU 行为通过；数值张量 L2、训练恢复 L3、CUDA L4 不适用 |

两条均取自同一冻结 11 节点官方原测试批次的 D 组子集，未重跑已通过阶段。候选运行记录的测试设备为 CPU，父进程 fallback 0→0。批次曾获 GPU 资源，不构成这两条主机断言的 CUDA L1 通过。其他 D 组节点仍需各自的原断言与适用 L1–L4 证据；本页不提升其状态。原始 JUnit、日志和内部哈希保存在仓外。
