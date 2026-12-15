# Group B Mini-InternVL-4B (Phi3): original L1 validation

[Evidence and full scope](../support/evidence/b-mini4b-phi3-original-l1-20261210.en.md) · [Public fields](../support/evidence/b-mini4b-phi3-original-l1-20261210.json) · [Deduplicated acceptance totals](validation.en.md#fully-accepted-unit-tests)

The pinned ff512877 node `tests/test_align/test_template/test_vision.py::test_internvl2_phi3` completed all four original generation calls on Native `253541.0` and Jittor `254019.4`, each using one RTX 4090: 1 passed, 0 skipped, candidate fallback count 0. The model was Mini-InternVL-Chat-4B-V1-5 in BF16, with Transformers 4.46.3 on both runtimes. Original function/helper bytes were unchanged; **this function has no response-equality or fixed-text assertion**.

The candidate used an unpublished core/compat snapshot with product-source repairs. Git tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa` is not an installable commit and does not establish default-installation support. There was no runtime mathematical replacement. All four input-ID sequences matched; image generation first diverged at token 12/45. L2 remains pending; wording differences alone do not establish numerical failure. L3/L4 are not applicable to the original source, and timing/memory serve scheduling only.

This record adds only the node's CUDA L1. Whole-node acceptance and `aggregate_full` totals remain unchanged. Raw logs, JUnit, model/media assets and earlier failures remain outside the repository. [中文](validation-b-mini4b-phi3-l1-20261210.md).


Repair retest: step254377.1 completes all four original calls on one4090, original pytest1 passed and fallback0. Real-weight BF16 Embedding and12 CUDA product regressions pass; the new unpublished tree is8e831399. L2 remains unaccepted; existing L1 and complete-node counts are not increased again. See the repaired-source section in the evidence page above.

## Default-configuration original revalidation on the current source (2026-12-16)

Candidate `268644.0` used one RTX 4090 on qh07 and passed the original pytest: **1 passed, zero failures/errors/skips**. Both job and numeric Step completed with exit 0:0. The default constructor gained no arguments. All four original generations across the default and jinja templates finished with the original max_tokens=128, inputs, BF16, seed and function unchanged. Generated lengths were 21/128/21/54. All 541 parameters had actual CUDA backing after inference, with zero fallback; all parameter values were not reread in this run.

The source is unpublished Git tree `56ccac15cb9a32099e079fa5abe927c60a7d8982`, based on commit `e4217614af297cb75700ba333d64e9bed0d8eaad`; loaded core SHA256 is `79fed6fe4f97edb47a7a19803abaddfe1270329b887d03d51f637e17eb935cda`. This snapshot includes CUDA Python scalar division, public FlashAttention window/causal boundaries and NVRTC loading repairs. It is not an installable commit. This evidence releases none of those public source repairs and certifies no default installation.

Reuse the 76 passed CUDA components from `268437.0`. The four missing BF16 model-head shape nodes now pass with no skips on this Step. These tests explicitly disable the external native FlashAttention entry and validate the public facade CUDA SDPA fallback boundary; they do not certify fused FA2 kernels. Prior failures and loading errors remain retained.

This supplements the existing L1 revalidation without adding unique L1 or fully accepted nodes. Complete numerical L2 remains open; L3/L4 are source-inapplicable. The sampled whole-card peak of 10,322 MiB is scheduling evidence, not allocator peak or a performance pass. See the [public fields](../support/evidence/b-mini4b-default-revalidation-20261216.json) for JUnit, generated-ID summaries and receipt hashes. Raw logs, assets and caches remain outside the repository.
