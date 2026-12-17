# A 组四条 CPU 拼接原例：复用独立证据补验收

固定 MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，源码/compat `507742d6c03fcad9a8609d078811dc5c4f7eea00`。本批不重跑已通过阶段：复用 Native `190689.43` 与 Jittor `190689.49`，四条原例各自 setup/call/teardown 均通过、零跳过，双方九项下游版本一致、完整 Swift 文件树运行前后及跨端相同，Jittor fallback 0→0。

- `test_collate_padding_free_offbyone_single_token`
- `test_collate_padding_free_drops_empty_placeholder`
- `test_collate_non_padding_free_stacks_on_batch_dim`
- `test_collate_opsd_keeps_teacher_length_not_student_target`

四条均位于 `tests/megatron/test_ray_gkd.py`。独立重读全部原始记录后，16份实际 CPU 张量的 shape、dtype、完整值逐项完全相同；原例显式 `device='cpu'`，不授 CUDA 通过。L1/L2 限定这些原始输入和断言；L3 无训练/状态轨迹，L4 原例没有明确性能 benchmark 或阈值，均按来源判为不适用，不编造性能结果。Native 同批第五条 concat 原断言失败保留，本批只接纳四条逐项通过，不将 batch exit1 改记为全绿。

CPU-only 总表22条：原已完整验收8条，本批复用补齐4条后为 **12通过／10未完整验收**；明确官方跳过、内部提前返回及实际失败分别登记，不重跑空入口。GPU仍 **43通过／65剩余**，与CPU独立计数。[逐项阶段与四份原件SHA](a-cpu-collate4-retained-accepted-20261214.json)。大日志与原张量留在仓外，不认证当前默认安装或其他框架版本。
