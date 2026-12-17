# B-group Qwen2.5 tool-template original validation

[Official node and bilingual evidence](../support/evidence/b-qwen25-tool-original-cuda-20261208.md) · [Fully accepted unit-test count](validation.en.md#fully-accepted-unit-tests)

`tests/test_align/test_template/test_tool.py::test_qwen2_5` is pinned to Swift ff512877. Independent native PyTorch and Jittor each passed the unchanged official assertion on one RTX 4090, with all four model-shard body hashes and the index verified. The original function checks only the final generated text after a supplied tool call and tool result. L1 passes for this exact node; matching text does not establish numerical tensor L2 alignment. The original has no training/resume path or performance threshold, so L3/L4 are inapplicable. Raw runtime receipts remain private. No other tool-template node is covered.
