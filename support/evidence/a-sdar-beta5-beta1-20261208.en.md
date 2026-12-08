# Bounded SDAR beta5 / beta1 performance review

Pinned upstream: [MS-Swift ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2). [中文](a-sdar-beta5-beta1-20261208.md).

This companion operator benchmark covers only `tests/train/test_sdar_loss.py::test_matches_reference_default_beta` and `test_matches_reference_other_beta`: 64×2048 float32 token-mean inputs, gate beta 5 and 1 respectively. Independent native PyTorch and Jittor ran sequentially on the same physical NVIDIA RTX 4090, with 20 warmups and 20 synchronized forward/backward measurements per backend. Fallback was zero. Original small-input L1/L2 results remain separate.

| Exact path | Jittor / native median latency | Jittor / native peak allocated memory | Frozen limits | Result |
|---|---:|---:|---|---|
| Default beta 5 | 2.249044555 | 0.643469772 | latency≤3, memory≤2 | Bounded L4 pass |
| Other beta 1 | 2.192254032 | 0.643469772 | latency≤3, memory≤2 | Bounded L4 pass |

Native median latencies were 0.445401 ms and 0.454259 ms; candidate medians were 1.001727 ms and 0.995851 ms. Native peak allocated memory was 7,342,592 bytes and candidate peak was 4,724,736 bytes in both cases. These are operator allocations, not complete model or process GPU memory peaks. Frozen comparisons passed loss, metrics and the student-gradient checks present in the reports; teacher gradients were None. This does not establish elementwise gradients for other inputs.

Earlier failures, incorrect shim-marker runs and card-guard exits remain retained. These results do not cover other betas, aggregation modes, shapes or full training workflows, add no official pytest node passes and do not complete the full A group. This publication adds specific evidence without changing aggregate counts. Contracts, raw reports, device allocation and comparison hashes are retained outside the repository.
