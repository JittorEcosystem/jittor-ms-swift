# B 组 Qwen2.5 工具模板原例验证

[官方 node 与双语证据](../support/evidence/b-qwen25-tool-original-cuda-20261208.md) · [完整验收单测统计](validation.md#fully-accepted-unit-tests)

`tests/test_align/test_template/test_tool.py::test_qwen2_5` 固定于 Swift ff512877。独立原生 PyTorch 与 Jittor 在各自一张 RTX 4090 上的未修改官方断言均通过，四个模型分片的正文哈希与索引通过验签。原函数只断言已有工具调用及工具结果之后的最终生成文本。该单个 node 的 L1 通过；不把文本相同解释为数值张量 L2 对齐。原例无训练恢复和性能阈值，因此 L3/L4 不适用。原始运行回执仓外留存；不扩大到其他工具模板节点。
