# B 组 Qwen2.5 工具模板原例 / B-group Qwen2.5 tool-template original

固定上游 / Fixed upstream: [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，仅 [`tests/test_align/test_template/test_tool.py::test_qwen2_5`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_tool.py)。

## 中文

独立原生 PyTorch 与 Jittor 兼容运行时分别在单张 RTX 4090 上完成原官方 pytest，JUnit 各为 1 通过、0 失败、0 错误、0 跳过。两侧使用同一 Qwen2.5-7B-Instruct 原配置，四个权重分片的正文 SHA-256 与冻结清单全部一致，索引覆盖 339 个张量。原例保留 512-token 生成设置和原文本断言；两侧输出均为 `Today in Beijing, the temperature is 25 degrees Celsius with partly cloudy skies.`。运行覆盖 Jittor 实际 CUDA 设备，单卡峰值分配约 15.27 GB；独立原生单卡约 15.34 GB。Jittor 首次独占缓存初始化因 `jit_utils` 重建要求新进程而退出，随后在同一作业的新进程完成官方原例；首次失败不记为通过。

**验收边界：**此 node 的 L1 原例功能通过。原 helper 将已构造的 assistant tool call 和 tool 结果作为输入，断言后续最终文本；它没有独立生成或执行工具调用。原函数没有数值张量配对断言，文本一致属于 L1，不外推为 logits 或其他张量 L2 对齐；该原例不设额外数值 L2 门槛。没有训练/恢复流程或性能 benchmark/阈值，L3、L4 均依据源码不适用，不记作通过。结论仅覆盖该单个官方 node，不代表 B 组其余用例。私有原始 JUnit、设备、源码和资产回执仓外留存。

## English

Independent native PyTorch and Jittor-compatible runs each completed the original official pytest on one RTX 4090: one pass, zero failures, errors or skips. Both used the same Qwen2.5-7B-Instruct configuration; body SHA-256 checks matched the frozen manifest for all four weight shards, and the index covered 339 tensors. The original 512-token generation setting and text assertion were preserved. Both runs returned `Today in Beijing, the temperature is 25 degrees Celsius with partly cloudy skies.`. Jittor actually used one CUDA device, with approximately 15.27 GB peak allocated memory; the independent native run used approximately 15.34 GB. A first private-cache initialization process exited because `jit_utils` required a fresh process; a new process in the same job completed the official test. The initial failure is not counted as a pass.

**Acceptance boundary:** L1 original-test functionality passes for this node. The original helper supplies an already formed assistant tool call and tool result, then asserts the final text; it does not independently generate or execute the tool call. The test has no paired numerical tensor assertion. Matching text is L1 evidence and does not establish logits or other tensor L2 alignment; no extra numerical L2 gate is imposed on this original. It has no training/resume path or performance benchmark/threshold, so L3 and L4 are source-backed inapplicable, not passes. This conclusion covers only this exact official node. Raw JUnit, device, source and asset receipts remain private.
