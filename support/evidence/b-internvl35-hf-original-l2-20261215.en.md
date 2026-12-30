# InternVL3.5-HF complete original-inference L2

Pinned MS-Swift `ff512877`, exact node `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf`, original `OpenGVLab/InternVL3_5-1B-HF`. Candidate **265176.0** used **one RTX 4090** on qh06, COMPLETED/0 in17m18s; three metadata Steps used zero GPUs. Reuse original L1 `259309.5`, Native text `253447.0` and full numerical capture `263935.0`; accepted reference stages were not rerun.

**Complete inference L2 passes for this bounded source.** Original image, query, BF16, generation limit, default attention and official SDK/HF text-equality assertion remain. Unobserved complete generation, return-only controls and root capture retain identical full text and returned IDs, equal to Native. SDK/HF each have87 original forwards with full151936-vocabulary logits. Respectively349/350 input/output/return arrays pass the original `atol=.01, rtol=.01`; maximum absolute error is0 for both. Independent verification re-reads every sealed tensor SHA/shape/dtype, input trajectory and SDK returned-ID mapping. No reference tokens are forced.

All753 actual CUDA BF16 parameters,1060897792 elements, match the checkpoint; pure/numeric candidate and Native digests agree. Both original nonzero FP32 RoPE[64] buffers remain unchanged; maximum difference from Native is at most3e-11. This does not claim bitwise inv_freq equality. Fallback0. Peak allocated2744140800B/reserved2790260736B are scheduling data, not L4.

The source cause was public FA2 parameter preparation normalizing the negative window before checking causality, routing the original causal request through a local kernel. The minimal repair computes causality first. Source tree `b464010609a6f1232cbdd8dfa8239fdf98b09a55`, genuine GPU core SHA `0fceacb2380a7652858c602d4321c21bc9335725e4f9064337456e649e81b00d`. Replaying actual Q/K/V removes all10471 differing elements and matches Native bits; the recorded actual causal tile64x64 kernel also matches. Diagnostics earn no separate official credit. Normal compilation retains the original math policy without arithmetic overrides.

Add only one exact-node CUDA L2 stage. Do not increment existing L1, full-node,L3/L4 or default-install counts. The private core source has no published installable commit yet, so default pins are not certified. KV interiors and all external-pointer writes are not individually certified. Retain all old failures; logs, arrays, models and caches remain outside the repository. See [structured acceptance](b-internvl35-hf-original-l2-20261215.json).

## Full acceptance review on 17 December 2026

The original JUnit report for L1 Step `259309.5` records one pass and no skips. Its SHA256 is `2d8b6f9ae0c3e6d91c103ad226b2b3bca42145b5e97aaec48d9578225ba9bf64`. L2 Step `265176.0` completed on one RTX 4090 with zero fallbacks. The Native receipt, pure and numerical candidate receipts, SDK and HF comparisons and independent verdict match all six SHA256 digests in the [structured evidence](b-internvl35-hf-original-l2-20261215.json).

The original checks inference response equality. It involves no training and sets no performance threshold, so L3 and L4 do not apply. The [inventory](../accepted-unit-nodes.json) counts this node once for the tested CUDA configuration. Existing L1 and L2 counts stand. Default installation remains uncertified.
