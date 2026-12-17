# B group original unit tests: host parsing and ARC evaluation

Pinned scope: the exact 281 B-owned nodes of [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2). This page records only the two verified originals below. The [public support record](../support/evidence/b-host-arc-original-20261204.md) states their acceptance boundaries.

| Original official node ID | Independent PyTorch original | Jittor original | Acceptance scope |
|---|---|---|---|
| `tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_tool_call_roundtrip` | Original assertion passed | CPU original assertion passed | Host parser behavior passed; no CUDA credit. CUDA numerical L2, training or resume L3, and CUDA performance L4 do not apply |
| `tests/eval/test_eval.py::test_eval_native` | Original assertion passed on one CUDA GPU | Original assertion passed on one CUDA GPU | ARC-Easy and ARC-Challenge original workflow L1 passed; output equivalence L2 failed; L3 does not apply; the original has no performance assertion or claim, so L4 does not apply |

Both backends completed ten ARC-Easy and ten ARC-Challenge questions with matching prompts and targets. Extracted predictions matched on 19 of 20 questions. The fifth ARC-Challenge prediction differed, yielding 6/10 for PyTorch and 5/10 for Jittor on that subset. Passing the original assertion does not establish numerical output equivalence; this original makes no performance claim and gains no L4 pass. Every other B-owned node still requires its own original-test and applicable L1–L4 evidence.

Raw JUnit, execution logs, diagnostic arrays and internal identifiers remain outside this repository.
