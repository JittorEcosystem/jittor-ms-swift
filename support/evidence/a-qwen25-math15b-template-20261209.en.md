# Group A: original Qwen2.5-Math 1.5B template test

Pinned MS-Swift `ff512877` node `tests/test_align/test_template/test_llm.py::test_qwen2_5_math` passes the original pytest independently on Native `252416.0` and Jittor `252421.0`, each using one RTX 4090: one pass, all setup/call/teardown phases passed, no skip/xfail, and Step/root exits 0:0.

The equation prompt, both template backends, `max_tokens=128`, `temperature=0` and `res == res2` assertion are unchanged. Setup binds only the four symbols from the original `__main__` and resolves the exact model ID to the complete immutable snapshot. No template, operator, precision or original test source was changed.

| Acceptance | Verified result |
|---|---|
| Exact assets | `Qwen/Qwen2.5-Math-1.5B-Instruct`, ModelScope revision `52e8eb11d7007a50426ca3fe57c7f8479aba89df`; 11 files, 3,098,973,426 bytes; each allocated GPU node reads back and verifies every file SHA256 before loading |
| Runtime | Native Torch 2.11.0+cu130; Jittor 2.0.2 at source commit `20a684b22332f1909e89b0ac3b0a485d46274238`; Transformers 4.56.2, BF16 and logical `cuda:0` on both sides; job-private caches |
| L1 | Both independent backends pass the original two-template response equality assertion |
| L2 | Both 51-token inputs match; both 128-token outputs (256 tokens total) and both response texts exactly match independent Native. Acceptance covers this original task output; internal logits and gradients are not certified |
| CUDA / fallback | Driver/NVML UUIDs agree within each allocation; each process sees exactly one RTX 4090. Candidate Torch namespace belongs to Jittor, CUDA is enabled, and post-test fallback is zero |
| L3 / L4 | Source-inapplicable: this inference original has neither training state nor a performance assertion. Startup, compilation, runtime and memory are scheduling evidence only |

Raw logs, JUnit, device proof and asset checks remain outside the repository; see the [public fields](a-qwen25-math15b-template-20261209.json). Only this node is added to CUDA L1/L2 and complete acceptance. Current default dependency pins differ from the recorded task-local source and are not certified. A146 and the complete seven-group inventory remain open.
