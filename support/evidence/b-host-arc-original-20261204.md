# B group original unit tests: host parser and ARC evaluation

Pinned upstream: [MS-Swift 4.5.2, ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

| Original official node ID | Independent PyTorch | Jittor | Verified boundary |
|---|---|---|---|
| `tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_tool_call_roundtrip` | Original assertion passed | Original assertion passed on CPU | Host parser behavior only; no CUDA credit |
| `tests/eval/test_eval.py::test_eval_native` | Original assertion passed on one CUDA GPU | Original assertion passed on one CUDA GPU | ARC-Easy and ARC-Challenge evaluation workflow L1 only; output parity failed |

The host parser node uses the unchanged [DeepSeek V4 Flash test](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_deepseek_v4_flash.py). It verifies the round-trip parser assertion on CPU. CUDA numerical L2, training or resume L3, and CUDA performance L4 do not apply to that assertion.

The ARC node uses the unchanged [evaluation test](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/eval/test_eval.py). Each backend completed the original evaluation of ten ARC-Easy and ten ARC-Challenge questions. The same prompts and targets were used. Extracted predictions matched on 19 of 20 questions; the fifth ARC-Challenge prediction differed, giving PyTorch 6/10 and Jittor 5/10 on that subset. Output equivalence L2 therefore remains failed. L3 does not apply to this evaluation-only test. The original has no performance assertion or claim, so L4 does not apply and receives no pass credit. A passing original assertion does not establish L2.

These are two B-owned nodes from the exact 281-node assignment. Other B nodes require their own original-test and applicable-level evidence. Raw JUnit, logs, diagnostic arrays and internal identifiers remain outside this repository.
