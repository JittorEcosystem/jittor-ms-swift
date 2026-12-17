# A 组：SDAR beta 与三种聚合模式的实际返回指标

固定 MS-Swift `ff512877` 的三条官方节点：

- `tests/train/test_sdar_loss.py::test_matches_reference_default_beta`
- `tests/train/test_sdar_loss.py::test_matches_reference_other_beta`
- `tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`

在 `253799.0` 同一张 RTX 4090 上依次运行独立 Native 与 Jittor 进程，原始 pytest 各 **3 passed**；各 9 个 setup/call/teardown 报告全部通过，无跳过或 xfail，根作业与数字 Step 均为 `0:0`。旧原例阶段复用，不重复增加节点覆盖数。

保持原随机种子、输入形状、float32、原断言及既有冻结输入桥接器。两端真实输入数组与历史 CUDA 原件逐项相同；只读观察器原样返回生产函数结果。生产数学、原测试源码及验收容差均未修改。

| 验收项 | 结果 |
|---|---|
| 返回值 L2 | 5 个实际 loss、20 个实际指标逐项比较；既有 `atol=rtol=1e-5`，最大绝对差 `0` |
| 原断言 | beta=5/1 及 beta=3 三种原聚合模式的 `atol=1e-6` 断言全部保留并通过 |
| CUDA / 回退 | 两进程使用同一实际单卡 cuda:0，Driver/NVML UUID 已核一致；Jittor 命名空间、CUDA 启用、前后回退 0 均通过 |
| 来源 | Native Torch 2.11.0+cu130；Jittor 2.0.2，核心提交 `20a684b22332f1909e89b0ac3b0a485d46274238`；原 `advantage.py` 哈希固定 |
| L3 / L4 | L3 源码不适用；本次没有性能测量或新增 L4，通过的历史 L4 只在各自来源范围内保留 |

历史大输入 seq-sum 梯度范数失败继续保留。本批补齐实际返回值证据，不重复增加既有 L1/张量 L2 等级计数，也不将跨版本的历史性能证据合并为新完整节点通过。A 组完整 CUDA 数保持 35；默认依赖及 A146 整体尚未完成。[公开字段与 25 项比较](a-sdar-beta-modes-return-metrics-20261210.json)，原始输入、日志、JUnit、设备与缓存证明仓外保留。
