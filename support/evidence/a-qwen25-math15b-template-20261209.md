# A 组：Qwen2.5-Math 1.5B 官方模板原例

固定 MS-Swift `ff512877` 的 `tests/test_align/test_template/test_llm.py::test_qwen2_5_math` 在独立 Native `252416.0` 与 Jittor `252421.0` 各用单张 RTX 4090 通过原始 pytest（各 1 passed，setup/call/teardown 全部通过，无跳过或 xfail，Step 与根作业均 0:0）。

原例保留同一方程提示词、两种模板后端、`max_tokens=128`、`temperature=0` 以及 `res == res2` 断言。仅补齐原文件 `__main__` 中的四个入口符号，并将精确模型 ID 解析到已核验的完整不可变快照；未改模板、算子、精度或原测试源码。

| 验收项 | 已核实结果 |
|---|---|
| 精确资产 | `Qwen/Qwen2.5-Math-1.5B-Instruct`，ModelScope revision `52e8eb11d7007a50426ca3fe57c7f8479aba89df`；11 文件、3,098,973,426 字节；两端均在所分配 GPU 节点读回全部文件 SHA256 后加载 |
| 运行环境 | Native Torch 2.11.0+cu130；Jittor 2.0.2，源码提交 `20a684b22332f1909e89b0ac3b0a485d46274238`；两端 Transformers 4.56.2、BF16、逻辑 `cuda:0`；作业独占缓存 |
| L1 | 两端原始两模板响应相等断言通过 |
| L2 | 两次调用各 51 个输入 token 全部吻合；各 128 个输出 token（共 256 个）及两份响应文本与独立 Native 完全相同。仅验收本原例的输出，不声称内部 logits 或梯度一致 |
| CUDA / 回退 | Driver/NVML UUID 在各自作业内一致，实际各只见 1 张 RTX 4090；候选 Torch 命名空间归属 Jittor、CUDA 已启用，测试后回退计数 0 |
| L3 / L4 | 源码不适用：推理原例没有训练状态或性能断言。启动、编译、执行耗时及显存只用于排程 |

原始日志、JUnit、设备证明和文件校验仓外保留；[公开字段](a-qwen25-math15b-template-20261209.json)。只增加此节点的 CUDA L1/L2 和完整验收记录。当前默认依赖 pin 与本次任务局部源码不同，未据此验收默认安装；A146 与完整七组清单仍未完成。
