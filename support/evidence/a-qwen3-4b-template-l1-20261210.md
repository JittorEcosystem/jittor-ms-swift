# A 组：Qwen3-4B 官方模板原例 L1

固定 MS-Swift `ff512877` 的 `tests/test_align/test_template/test_llm.py::test_qwen3` 在独立 Native `253416.0` 与 Jittor `253434.0` 各用单张 RTX 4090 通过原始 pytest：各 1 passed，setup/call/teardown 全部通过，无跳过或 xfail，Step 与根作业均为 0:0。

原例保留两种模板后端、原对话、`max_tokens=128`、`temperature=0` 和 `response == response2` 断言。仅绑定原文件 `__main__` 已声明的四个入口符号，将精确模型 ID 解析到完整不可变快照；生产数学和原测试源码均未修改。

| 验收项 | 已核实结果 |
|---|---|
| 精确资产 | `Qwen/Qwen3-4B`，ModelScope revision `2c54d5a09e7e92d4f5126b92a5a457448c9593e6`；14 文件、8,060,927,256 字节，两端均在所分配 GPU 节点读回全部文件 SHA256 |
| 运行环境 | Native Torch 2.11.0+cu130；Jittor 2.0.2，源码 `20a684b22332f1909e89b0ac3b0a485d46274238`；两端 Transformers 4.56.2、BF16、逻辑 cuda:0、作业独占缓存 |
| L1 | 两端分别通过原始 Swift/Jinja 模板响应相等断言，各执行 4 次实际生成调用 |
| L2 | 待核。4 次编码输入均相同，长度 13/37/13/37；Native 生成 10/67/10/67 token，Jittor 生成 10/55/10/55 token。第二条回复在 45 个共同生成 token 后措辞分叉；该差异本身不作数值失败判据，也不授予数值或任务质量一致性通过 |
| CUDA / 回退 | 各作业 Driver/NVML UUID 一致，仅见 1 张 RTX 4090；候选命名空间归属 Jittor、CUDA 启用，测试后回退计数 0 |
| L3 / L4 | 源码不适用：无训练状态或性能断言。耗时、编译和显存只用于排程 |

`<image>` 是原对话中的文本标记，没有实际图片输入，本记录不证明视觉支持。[公开字段](a-qwen3-4b-template-l1-20261210.json)保留精确适用范围；原始日志、JUnit、设备证明及文件校验仓外保留。只增加本节点 L1，完整验收清单数量保持不变；默认依赖 pin 未据此验收，A146 整体仍未完成。
