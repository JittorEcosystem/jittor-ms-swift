# D 组官方 FP8 原例验证边界

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，原节点 [`tests/export/test_quant.py::test_fp8`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。[公开支持记录](../support/evidence/d-export-fp8-native-20261205.md)保留相同范围。

| 验收项 | 当前证据 |
|---|---|
| 独立 PyTorch 原官方节点 | 单张 NVIDIA RTX 4090；原断言 1/1 通过，0 失败、0 错误、0 跳过 |
| Jittor CUDA 候选原官方节点 L1 | 独立单卡运行；原断言 1/1 通过，0 失败、0 错误、0 跳过；完成 FP8 导出与交互推理 |
| 数值 L2 | 冻结 512 条 Alpaca zh 输出、63,484 个输出 token；base、独立 PyTorch FP8 与 Jittor FP8 分别在单张 RTX 4090 上评分，语料和 token 身份一致。PPL 分别为 5.209383、5.240954、5.225380；Jittor 相对独立 FP8 为 -0.2972%，2000 次配对抽样的 95% 区间为 [-0.4229%, -0.1756%]，上界低于 2% 预算，限定 L2 通过 |
| 训练恢复 L3 | 原导出及推理节点无训练、优化器或恢复断言，不适用 |
| 同步性能 L4 | 原例不含性能断言，当前用户未要求本原例性能比较，D 组公开记录无加速或省显存声明；依 CUDA 验收 v2 条件规则有理由不适用。未做性能测量，不计通过 |

交互输入由各自私有运行器固定提供，原测试源码与断言未改。原始 JUnit、日志、模型资产哈希留在仓外；其他 D 组节点分别验收，旧失败记录保留。

两份 safetensors 的文件头和储存顺序不同；按各自偏移完整读取后，686 个同名张量的元数据与值均一致。L2 判定来自上述正式评分及配对数值比较，不由静态导出比较或单条可见回复推定。作业时长仅用于调度；这里不声明完整进程 GPU 峰值或 L4 性能结果。
