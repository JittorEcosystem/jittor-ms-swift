# CUDA review of the two Guard cases

The retained JUnit, device and response records add two L1 entries. Each step used one RTX 4090 and passed its original case. Both backends placed all 310 parameters and one buffer on cuda:0. Replies matched PyTorch for both templates and Jittor reported zero fallbacks. [Device records and digests](a-guard-reviewed-20261217.json) · [中文](a-guard-reviewed-20261217.md)

| Case | PyTorch / Jittor | Frozen logit comparison | Outside tolerance / 151936 |
|---|---|---|---|
| test_qwen3_guard | 239108.0 / 241868.0 | 241899.0 / 241900.0 | 103516 |
| test_yufeng_xguard | 239115.0 / 241883.0 | 241928.0 / 241929.0 | 80299 |

Both L2 checks still fail with absolute and relative tolerance fixed at 0.01. An offline review of separate diagnostic arrays from 241917.0 / 241918.0 and 241991.0 / 241991.1 found no outliers in first-layer SDPA, output projection or MLP outputs. The last-token hidden states first exceeded tolerance at stage 5 at indices 401 and 5 respectively. The responsible operation remains unknown.

The Qwen3Guard measurements reuse 239519.0 / 241878.0 on the same GPU. Five synchronized calls after two warmups gave median latency ratios of 0.860 and 0.865 for default and Jinja inference, with peak allocation ratios of 0.987 for both. The [YuFeng measurements](a-yufeng-paired-l4-20261211.en.md) retain the postmeasurement comparator error and FAILED 1:0 on 255723.0. No GPU work was repeated. Performance counts and full acceptance remain unchanged.

## First-layer attention differences

We verified the retained arrays against each backend's report. Both models had identical key projections and three differences after key normalization. We computed the mean square and reciprocal square root in FP64, rounding to BF16 after normalization and again after weight multiplication. Native outputs matched this reference for both models. Each candidate differed in three values.

We mapped 16 query heads to eight key/value heads and excluded the entire query pair affected by key differences. The remaining 14 heads had identical Q, K and V across the full sequence for each model. Attention outputs still differed in 25,013 of 542,976 values for Qwen3Guard and 21,552 of 564,480 for YuFeng, all within the original tolerances. Key normalization alone cannot explain all first-layer differences. The cause of the later tolerance crossing remains open. The [array hashes and head statistics](a-guard-heads-20261218.json) are diagnostic only and leave acceptance counts unchanged.
