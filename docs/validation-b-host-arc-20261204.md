# B 组原官方单测：主机解析与 ARC 评测

固定范围：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的精确 B 组 281 个节点。本页仅登记下面两条已核实的原例；[公开支持记录](../support/evidence/b-host-arc-original-20261204.md)说明验收边界。

| 原官方 node ID | 独立 PyTorch 原例 | Jittor 原例 | 验收范围 |
|---|---|---|---|
| `tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_tool_call_roundtrip` | 原断言通过 | CPU 原断言通过 | 主机解析行为通过；不计 CUDA。CUDA 数值 L2、训练恢复 L3、CUDA 性能 L4 不适用 |
| `tests/eval/test_eval.py::test_eval_native` | 单卡 CUDA 原断言通过 | 单卡 CUDA 原断言通过 | ARC-Easy 与 ARC-Challenge 原评测流程 L1 通过；输出 L2 等价失败；L3 不适用；原例无性能断言或声明，L4 不适用 |

ARC 两侧均完成 ARC-Easy 和 ARC-Challenge 各 10 题，题目与目标答案相同。20 题中 19 题的提取预测相同；ARC-Challenge 第 5 题不同，该组得分为 PyTorch 6/10、Jittor 5/10。原断言通过不代表输出数值已验收；该原例没有性能断言或声明，不计 L4 通过。其他 B 组节点仍按各自原断言与适用 L1–L4 单独验收，不因本页提升状态。

原始 JUnit、运行日志、诊断数组与内部标识保存在仓外。
