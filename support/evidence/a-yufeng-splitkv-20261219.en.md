# YuFeng-XGuard last-token comparison across cards

[中文](a-yufeng-splitkv-20261219.md) · [Raw fields and hashes](a-yufeng-splitkv-20261219.json)

**The same-card check failed. Parent job 278131 remains FAILED 1:0.** Candidate capture 278131.0 for [test_yufeng_xguard](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py) completed in 32 seconds with exit code 0 on one RTX 4090 on cscg-qh04. The original comparator requires matching physical indices. Native step 241928.0 recorded 0 and the candidate recorded 2. The assertion and device records remain unchanged.

The candidate used Jittor [873ab3b92](https://github.com/King-Wood-Shen/jittor/commit/873ab3b9233c7f7f5d8477455c156e916116dd43) and FlashAttention 060c9188, with 28 hits and zero fallbacks. Model revision, checkpoint hash, 315 input tokens and mask matched. An independent review read both arrays and compared all 151,936 finite values at the original absolute and relative tolerances of 0.01 each. The maximum absolute error and outlier count were zero. The earlier comparison had 80,299 outliers.

This review covers only cross-card last-token values. [Earlier L1](a-guard-reviewed-20261217.en.md) and [limited L4](a-yufeng-paired-l4-20261211.en.md) remain separate. The native workload was reused. Full-node counts are unchanged.
