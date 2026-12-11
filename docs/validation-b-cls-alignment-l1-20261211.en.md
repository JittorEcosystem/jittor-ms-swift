# Group B classification alignment: original L1 validation

[Evidence and full scope](../support/evidence/b-cls-alignment-original-l1-20261211.en.md) · [Public fields](../support/evidence/b-cls-alignment-original-l1-20261211.json) · [Deduplicated acceptance totals](validation.en.md#fully-accepted-unit-tests)

Candidate `254195.2` completed the unchanged ff512877 `tests/test_align/test_cls.py::test_llm` on one RTX 4090: 1 passed, 0 skipped, exit 0, fallback 0. Native `253452.0` is reused. Four original training configurations using three distinct model IDs each completed 112 steps; all aggregate trainable-parameter hashes changed. Eight original inference calls each returned 200 responses. The function prints accuracy but has no fixed accuracy threshold assertion.

Candidate source is unpublished repaired tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa`, not an installable commit; loaded core is C617. Product source changed, including clip-norm repairs. Read-only call/return and Trainer metadata/hash observers were present; no training/inference function or runtime mathematical replacement is claimed.

Only L1 increases 126→127. L2 remains unaccepted. L3 remains unaccepted because independent safe reading of saved optimizer/scheduler values is incomplete; actual updates/checkpoints are retained and cross-backend training bitwise equality is not required as an L3 criterion. L4 is inapplicable to the pinned source. The earlier dataset-cache failure at 254028 and separate metadata-preflight failures remain outside pass counts. Whole-node acceptance, full accepted-node inventory and higher-level counts are unchanged; default installation is not certified. Raw logs/models remain outside the repository. [中文](validation-b-cls-alignment-l1-20261211.md).
