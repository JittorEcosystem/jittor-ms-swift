# Original InternVL2 classification: complete training restored

The fixed MS-Swift ff512877 `tests/train/test_cls.py::test_mllm` completes all 62 real updates, checkpoints 50/62 and five final inference results on one RTX 4090. Native `247237.0` is reused; repaired Jittor `251685.0` passes the original 1/1 with zero fallback. All 337 states advance through 62, and all 337 adapter tensors change between the two checkpoints.

This closes the historical step-25 stall in `248883.0`. Acceptance is limited to L1/L3 under the pinned runtime; numerical L2, performance L4, default dependency pins and the complete structure gate are not certified. Six structure failures remain. See the [support evidence](../support/evidence/a-cls-mllm-prefetch-fixed-20261209.en.md) and [machine-readable record](../support/evidence/a-cls-mllm-prefetch-fixed-20261209.json) for scope, controlled comparisons, commits and hashes.
