# SDAR beta5 / beta1 限定性能复核

固定上游：[MS-Swift ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。[English](a-sdar-beta5-beta1-20261208.en.md)。

仅覆盖 `tests/train/test_sdar_loss.py::test_matches_reference_default_beta` 与 `test_matches_reference_other_beta` 的配套算子性能比较。输入为 64×2048、float32、token-mean，分别使用 gate beta=5 和 beta=1。独立原生 PyTorch 与 Jittor 在同一物理 NVIDIA RTX 4090 上顺序运行，均为 20 次预热、20 次同步前后向测量。回退为零；原始官方小输入 L1/L2 与此性能阶段分开记录。

| 精确路径 | Jittor / 原生中位延迟 | Jittor / 原生峰值分配内存 | 原定门槛 | 结果 |
|---|---:|---:|---|---|
| 默认 beta=5 | 2.249044555 | 0.643469772 | 延迟≤3，内存≤2 | 限定 L4 通过 |
| 其他 beta=1 | 2.192254032 | 0.643469772 | 延迟≤3，内存≤2 | 限定 L4 通过 |

原生中位延迟分别为 0.445401 ms、0.454259 ms；Jittor 为 1.001727 ms、0.995851 ms。两组原生峰值分配内存均为 7,342,592 字节，候选均为 4,724,736 字节。这是所测算子的分配内存，不能当作完整模型或进程显存峰值。冻结比较中的损失、指标和报告内学生梯度检查通过，教师梯度为 None；不扩展为其他输入的逐元素梯度证明。

旧的失败、错误 shim 标记和卡号守卫退出记录保留。这两条结果不覆盖其他 beta、聚合方式、形状或完整训练流程，不增加官方 pytest 节点通过数，也不表示完整 A 组结项。本次仅补充具体证据说明，聚合计数未调整。冻结合同、原始报告、设备分配和比较哈希在仓外留存。
