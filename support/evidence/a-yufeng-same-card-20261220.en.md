# YuFeng-XGuard · Same-card CUDA L2

`tests/test_align/test_template/test_llm.py::test_yufeng_xguard` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

PyTorch `241928.0` · [Jittor 873ab3b92](https://github.com/King-Wood-Shen/jittor/commit/873ab3b9233c7f7f5d8477455c156e916116dd43) `280946.0` · Transformers 4.56.2

Slurm assigned one RTX 4090 on cscg-qh04 at physical index 0, matching the archived native allocation. The candidate Step and parent job both exited successfully. Both backends used the same revision and weight digest. The 310 BF16 parameter tensors resided on cuda:0. All 315 input IDs, mask entries and 151,936 finite FP32 last-token logits were byte-identical. The original comparator recorded zero maximum absolute error and zero violations with absolute and relative tolerances of 0.01.

The repaired candidate recorded 28 FlashAttention hits and zero backend fallbacks. The earlier cross-card job 278131 remains failed. The native Step, L1 and limited L4 were reused. This comparison grants no full-node or pinned release credit.

[JSON](a-yufeng-same-card-20261220.json) · [L1](a-guard-reviewed-20261217.en.md) · [278131.0](a-yufeng-splitkv-20261219.en.md) · [L4](a-yufeng-paired-l4-20261211.en.md)
