# Group A: Qwen3-4B original template L1

Pinned MS-Swift `ff512877` node `tests/test_align/test_template/test_llm.py::test_qwen3` passes unchanged pytest on independent Native `253416.0` and Jittor `253434.0`, each using one RTX 4090: one passed case, passed setup/call/teardown, no skips or xfail, root and Step exits 0:0.

The original dialogue, both template backends, `max_tokens=128`, `temperature=0` and `response == response2` assertion are preserved. Setup only binds the four symbols already declared in the original `__main__` and resolves the exact model ID to a complete immutable snapshot. Production mathematics and original test source remain unchanged.

| Acceptance | Verified result |
|---|---|
| Exact assets | `Qwen/Qwen3-4B`, ModelScope revision `2c54d5a09e7e92d4f5126b92a5a457448c9593e6`; 14 files, 8,060,927,256 bytes; all file hashes read back on each allocated GPU node |
| Runtime | Native Torch 2.11.0+cu130; Jittor 2.0.2 at `20a684b22332f1909e89b0ac3b0a485d46274238`; Transformers 4.56.2, BF16, logical cuda:0 and private job caches on both sides |
| L1 | Each runtime passes the original Swift/Jinja response-equality assertion; four actual generation calls each |
| L2 | Pending. All four encoded inputs match, lengths 13/37/13/37; Native generates 10/67/10/67 tokens, Jittor 10/55/10/55. The second reply diverges in wording after 45 common generated tokens. Wording alone establishes neither numerical failure nor numerical/task-quality parity |
| CUDA / fallback | Driver/NVML UUIDs agree within each job and only one RTX 4090 is visible; candidate namespace belongs to Jittor, CUDA is enabled, final fallback count is zero |
| L3 / L4 | Source-inapplicable: no training-state or performance assertion. Runtime, compilation and memory are scheduling evidence only |

The literal `<image>` marker is text with no actual image input; this record does not establish visual support. [Public fields](a-qwen3-4b-template-l1-20261210.json) retain exact scope; raw logs, JUnit, device proofs and asset verification remain outside the repository. Only this node's L1 count increases; complete-node acceptance counts stay unchanged. Current default pins and the whole A146 inventory remain uncertified.
