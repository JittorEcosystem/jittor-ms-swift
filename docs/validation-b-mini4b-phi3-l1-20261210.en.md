# Group B Mini-InternVL-4B (Phi3): original L1 validation

[Evidence and full scope](../support/evidence/b-mini4b-phi3-original-l1-20261210.en.md) · [Public fields](../support/evidence/b-mini4b-phi3-original-l1-20261210.json) · [Deduplicated acceptance totals](validation.en.md#fully-accepted-unit-tests)

The pinned ff512877 node `tests/test_align/test_template/test_vision.py::test_internvl2_phi3` completed all four original generation calls on Native `253541.0` and Jittor `254019.4`, each using one RTX 4090: 1 passed, 0 skipped, candidate fallback count 0. The model was Mini-InternVL-Chat-4B-V1-5 in BF16, with Transformers 4.46.3 on both runtimes. Original function/helper bytes were unchanged; **this function has no response-equality or fixed-text assertion**.

The candidate used an unpublished core/compat snapshot with product-source repairs. Git tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa` is not an installable commit and does not establish default-installation support. There was no runtime mathematical replacement. All four input-ID sequences matched; image generation first diverged at token 12/45. L2 remains pending; wording differences alone do not establish numerical failure. L3/L4 are not applicable to the original source, and timing/memory serve scheduling only.

This record adds only the node's CUDA L1. Whole-node acceptance and `aggregate_full` totals remain unchanged. Raw logs, JUnit, model/media assets and earlier failures remain outside the repository. [中文](validation-b-mini4b-phi3-l1-20261210.md).


Repair retest: step254377.1 completes all four original calls on one4090, original pytest1 passed and fallback0. Real-weight BF16 Embedding and12 CUDA product regressions pass; the new unpublished tree is8e831399. L2 remains unaccepted; existing L1 and complete-node counts are not increased again. See the repaired-source section in the evidence page above.
