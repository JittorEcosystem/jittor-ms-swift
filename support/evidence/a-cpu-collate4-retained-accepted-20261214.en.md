# Group A: reuse four independently verified CPU collation originals

Pinned MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, framework/compat `507742d6c03fcad9a8609d078811dc5c4f7eea00`. Reuse Native `190689.43` and Jittor `190689.49` without rerunning passed stages. Each original has three passed pytest phases and zero skips; all nine downstream recipe versions match, complete Swift trees match before/after and across runtimes, and Candidate fallback is0→0.

- `test_collate_padding_free_offbyone_single_token`
- `test_collate_padding_free_drops_empty_placeholder`
- `test_collate_non_padding_free_stacks_on_batch_dim`
- `test_collate_opsd_keeps_teacher_length_not_student_target`

All four belong to `tests/megatron/test_ray_gkd.py`. Independently reread records prove exact shape, dtype and full values for16 actual CPU tensors. The originals explicitly request CPU; no CUDA award. L1/L2 cover these inputs/assertions only. L3 has no training/state trajectory; L4 has no specified performance benchmark or threshold, so both are source-backed N/A without invented performance results. Preserve the Native batch's fifth concat failure and exit1; accept only the four individually passed nodes.

The CPU-only denominator is22: eight previously accepted plus these four gives **12passed/10not fully accepted**. Official skips, internal early returns and actual failures remain distinct; empty entries are not rerun. GPU counts remain **43passed/65remaining**, independent of CPU. [Stages and four raw-file SHA records](a-cpu-collate4-retained-accepted-20261214.json). Raw logs/tensors remain external; no current-default-installation or other-framework-version certification.
