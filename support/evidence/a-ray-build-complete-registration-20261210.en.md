# A-group Ray teacher-output: complete-node registration

Retained CUDA originals and returned values for `tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length` were already published, but this node was omitted from the complete-node index. This change revalidates raw-file SHA, source identity and complete returned values, and registers the node once without a new GPU execution.

Native `190689.51` and Jittor `190689.52` each used one RTX4090 on qh08; setup/call/teardown passed. Both traces retain complete `[1,5,3]` float32 logprobs and int64 indices actually on `cuda:0`. All30 values agree; Jittor fallback is0→0. Each report records532 unchanged Swift source files before and after execution.

The original fixes raw_len5/topk3, constructs teacher outputs and asserts shapes and `labels is None`. It has no training state, so L3 is inapplicable. There is no original or explicit node-specific performance requirement, so L4 is inapplicable; no performance pass is granted. This follows the published [raw-evidence and applicability review](a-ray-build-retained-20261208.md) and repository-scope policy.

A complete CUDA nodes increase from **35 to36**. CPU, published execution-batch and L1/L2/L4 level counts do not change. Earlier text about unchanged counts describes the earlier review; this registration is reflected in the deduplicated index. Coverage remains limited to historical runtime `507742d6` and the private CUDA placement observer. It does not certify current defaults, full Megatron training, CP>1 or the complete A146 inventory. Original tests and production code are unchanged.

[Structured evidence and raw-file SHA](a-ray-build-complete-registration-20261210.json). Raw logs and tensor traces remain on the server.
