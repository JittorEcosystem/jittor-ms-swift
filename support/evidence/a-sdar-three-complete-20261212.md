# A组：三条SDAR原例完整阶段验收

本批仅合并以下精确官方节点的适用GPU阶段：

- `tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`
- `tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`
- `tests/train/test_sdar_loss.py::test_metrics_keys_present`

Swift固定ff512877，advantage.py固定2661cc49，候选Core固定20a684b2。原例L1/L2直接复用同卡253671.0：两端各3passed，3loss／12指标最大差0；实际输入及loss均不要求梯度，原断言及既有atol=rtol=1e-5保留。原函数无优化器、轨迹、checkpoint或backward，L3有源码依据不适用。

三条生产调用均为β=5、float32、token-mean。历史L4合约只指定另一节点，未直接外推。本次执行前冻结仅列出这三条的新合约，保留64×2048配套工作负载、1536有效token、20次预热／20次同步前后向及原比较器和阈值。一组共用配套测量不表述为三次独立性能实验。

**256682.0**使用qh04的一张RTX4090，独立Native/Jittor依次运行，根Job／数字Step均COMPLETED／0:0，回退0。

| L4测量 | Native | Jittor | 比值／门槛 |
|---|---:|---:|---:|
| 同步中位耗时 | 0.517994 ms | 1.235571 ms | 2.385298 ≤3 |
| 峰值已分配显存 | 7342592 B | 4725248 B | 0.643540 ≤2 |
| 原数值比较 | loss、四指标、梯度样本／和／范数 | 全部通过 | atol=1e-4、rtol=1e-5 |

Job8分10秒含准备／编译，仅用于调度。继承的jittor_token_mean_branch_selected仅是环境标记，不证明历史优化分支；实际源码仍为原2661。

三节点所有适用阶段齐备，A完整CUDA **38→41**，剩余 **70→67**。不重复L1–L4等级计数，A141已收集／5待收集不变，CPU-only不补测。旧β3seq-sum范数失败及其他SDAR范围保留。后续SiLU源码修复另行回归；不认证默认安装或整库。[逐节点阶段、合约、实测和SHA](a-sdar-three-complete-20261212.json)。原始张量、日志和缓存留在仓外。
