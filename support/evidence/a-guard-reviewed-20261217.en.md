# CUDA review of the two Guard cases

[YuFeng-XGuard](a-yufeng-same-card-20261220.en.md) passed the original same-card L2 comparison in 280946.0. All 151,936 last-token logits matched 241928.0 exactly. The repaired profile leaves the pinned counts unchanged.

[YuFeng-XGuard](a-yufeng-splitkv-20261219.en.md) matched all 151,936 last-token logits from 241928.0 in 278131.0. The physical GPU indices differed. The same-card check failed and the parent job remains FAILED 1:0.

[Qwen3Guard](a-qwen3guard-splitkv-20261219.en.md) passed L2 in 278107.0 on one RTX 4090 with the repaired configuration. All 151,936 last-token logits matched 241899.0 bit for bit. Earlier L1 and limited L4 records stand separately. Pinned counts are unchanged.

The retained JUnit, device and response records add two L1 entries. Each step used one RTX 4090 and passed its original case. Both backends placed all 310 parameters and one buffer on cuda:0. Replies matched PyTorch for both templates and Jittor reported zero fallbacks. [Device records and digests](a-guard-reviewed-20261217.json) · [中文](a-guard-reviewed-20261217.md)

| Case | PyTorch / Jittor | Frozen logit comparison | Outside tolerance / 151936 |
|---|---|---|---|
| test_qwen3_guard | 239108.0 / 241868.0 | 241899.0 / 241900.0 | 103516 |
| test_yufeng_xguard | 239115.0 / 241883.0 | 241928.0 / 241929.0 | 80299 |

Both historical pinned L2 checks failed with absolute and relative tolerance fixed at 0.01. An offline review of separate diagnostic arrays from 241917.0 / 241918.0 and 241991.0 / 241991.1 found no outliers in first-layer SDPA, output projection or MLP outputs. The last-token hidden states first exceeded tolerance at stage 5 at indices 401 and 5 respectively. The responsible operation remains unknown.

The Qwen3Guard measurements reuse 239519.0 / 241878.0 on the same GPU. Five synchronized calls after two warmups gave median latency ratios of 0.860 and 0.865 for default and Jinja inference, with peak allocation ratios of 0.987 for both. The [YuFeng measurements](a-yufeng-paired-l4-20261211.en.md) retain the postmeasurement comparator error and FAILED 1:0 on 255723.0. No GPU work was repeated. Performance counts and full acceptance remain unchanged.

## First-layer attention differences

We verified the retained arrays against each backend's report. Both models had identical key projections and three differences after key normalization. We computed the mean square and reciprocal square root in FP64, rounding to BF16 after normalization and again after weight multiplication. Native outputs matched this reference for both models. Each candidate differed in three values.

We mapped 16 query heads to eight key/value heads and excluded the entire query pair affected by key differences. The remaining 14 heads had identical Q, K and V across the full sequence for each model. Attention outputs still differed in 25,013 of 542,976 values for Qwen3Guard and 21,552 of 564,480 for YuFeng, all within the original tolerances. Key normalization alone cannot explain all first-layer differences. The cause of the later tolerance crossing remains open. The [array hashes and head statistics](a-guard-heads-20261218.json) are diagnostic only and leave acceptance counts unchanged.

## Residual diagnostics for the first five decoder blocks

Each allocation used one RTX 4090 on cscg-qh04. The probe stopped before attention in the sixth block. All six last-token checkpoints matched each backend's retained trace exactly, with zero candidate fallback. Differences below are candidate minus native. Coordinates are zero-based. The attention increment includes BF16 rounding of the residual addition.

| Model | Native / candidate Step | GPU pairing | Fifth-block coordinate | Input difference | Attention increment difference | MLP increment difference | Output difference |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen3Guard | 274719.0 / 274728.0 | Same GPU | 401 | 0 | 0.005859375 | 0.005859375 | 0.01171875 |
| YuFeng | 274719.1 / 274796.0 | Different GPUs | 5 | -0.0087890625 | -0.00146484375 | 0 | -0.01025390625 |

The two Qwen3Guard increments together exceeded tolerance. Both YuFeng MLP outputs at this coordinate were 0.0751953125, leaving the absolute difference unchanged. The native value moved from -0.0966796875 to -0.021484375, reducing the original allowed difference from about 0.010967 to 0.010215.

Among ten sampled normalization boundaries, the earliest crossing occurred after attention in the second block at coordinate 27 for Qwen3Guard and at the fourth block's input normalization at coordinate 22 for YuFeng. FP64 recomputation using each backend's own inputs and two BF16 rounding steps reproduced the sets of out-of-tolerance coordinates at all ten boundaries per model. Four native YuFeng values differed from this reference. All other values matched. The cause of the full-model divergence remains unresolved.

Step 274719.2 exited after recompilation and the job ended FAILED 3:0. After 274728.0 completed, the resource gate held the next step and the job ended FAILED 88:0. Step 274796.0 and its job completed successfully. The [step and tensor summary](a-guard-residuals-20261218.json) is diagnostic only. Neither the original tests nor L4 were rerun. L2 remains open.

## Backend comparison with frozen first-layer inputs

Step 274818.0 replayed both sets of retained BF16 queries, keys and values with PyTorch 2.11.0+cu130 on one RTX 4090 at cscg-qh04. Each model covered eight layouts, two input sets and three backend settings. Each combination ran twice. Every output was repeatable and independent of layout.

The default selected FlashAttention and matched the explicit FlashAttention run. On native inputs FlashAttention reproduced the native output exactly. On candidate inputs cuDNN reproduced the candidate output exactly. On the 14 query heads with identical inputs, switching backends reproduced all 25,013 differences for Qwen3Guard and 21,552 for YuFeng. Keys differed for the other two heads. The two input sets still produced different output hashes with FlashAttention on both sides.

The [replay summary](a-guard-sdpa-20261218.json) records backend choices and hashes for this run. The replay does not establish historical native dispatch or full-model L2 parity.

Two follow-up probes on Jittor core `1adf60a` required FlashAttention to prevent silent backend substitution. Each used one RTX 4090. Step 274833.0 on cscg-qh13 failed to compile `flash_api.cpp` at `843bf0b` due to generator API and other incompatibilities. A C++ syntax check reproduced the failure and passed for `060c9188` against the same compatibility headers. Step 274867.0 on cscg-qh06 used that revision and reached the 15-minute limit (parent TIMEOUT, step CANCELLED 0:15). Neither attempt produced a Jittor FlashAttention output for comparison.
