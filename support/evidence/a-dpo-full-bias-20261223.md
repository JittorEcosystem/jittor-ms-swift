# DPO 固定前缀回放 / Fixed-prefix DPO replay

`ff512877` · `tests/train/test_rlhf.py::test_dpo_minimal`

290547.0（cscg-qh13，单张 RTX 4090，10 秒）对照 290075.0 保存的 55 组原生投影。cuBLASLt 12.2.5 和 13.1.0 使用 1 MiB 工作区、允许 split-K 并以 FP32 归约时，55 组结果的摘要均匹配。新开关 `JITTOR_TORCH_FULL_BIAS_HEURISTIC=1` 在带偏置的 BF16 前向中使用首选算法。

290651.0（cscg-qh04，单张 RTX 4090，589 秒）使用 [d4629a74c](https://github.com/King-Wood-Shen/jittor/commit/d4629a74cd8a41b8e8de1959a6ff735ffc1df114)，通过策略切换回归。保留 48 个 K/V 线性层原调用，使用数学注意力和共享的 336 份适配器张量。与 287037.0 的 264 处观测及 287028.0 的 180 × 151936 个固定前缀分数逐值相同，无框架回退。完整生成和官方训练 L2 仍待验证。

Step 290547.0 (cscg-qh13, one RTX 4090, 10 seconds) used 55 native projection digests from 290075.0. Both cuBLASLt 12.2.5 and 13.1.0 matched all 55 with a 1 MiB workspace, split-K enabled and FP32 reduction. The opt-in setting `JITTOR_TORCH_FULL_BIAS_HEURISTIC=1` selects the first heuristic for biased BF16 forward calls.

Step 290651.0 (cscg-qh04, one RTX 4090, 589 seconds) passed the policy-switching regression on d4629a74c. The replay retained all 48 original K/V linear calls, used math attention and shared 336 adapter tensors. All 264 observations matched 287037.0 and all 180 × 151936 fixed-prefix scores matched 287028.0 exactly, with zero framework fallbacks. Full generation and official training L2 remain open.

- 290547.0 lt12.json SHA-256 `5ff832519cfb0a75c0e2d5bc8f65fda2a78b707e210e84f642f05a9a025823e4`
- 290547.0 lt13.json SHA-256 `e01e7b3d89c1800c174a9dd5c5b0eb49c72662e174cf1491954157f57740044e`
- 290651.0 jittor.json SHA-256 `2538436a92b7939a9cf975a9776ca094f60c6389036cbe691219ceb8bf950684`
- 290651.0 regression.log SHA-256 `c8f31e078d5e7a0be406954ed0c42961010324c825f6943b6ff28f7f84ca63f7`
