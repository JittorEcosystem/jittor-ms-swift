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

## 两步优化器回放 / Two optimizer steps

291440.0 在 cscg-qh04 的单张 RTX 4090 上用时 483 秒。Jittor 72bc5dfe0 读取 286553.0 的两批候选梯度，核对其与 281571.0 的初值、批次和梯度一致后，执行梯度裁剪与融合 AdamW 更新。裁剪前范数分别为 87.47860717773438 和 91.83349609375，学习率分别为 0.0001 和 0.00005。两次更新各 336 份参数和末步一阶、二阶矩共 672 份张量均与原生逐值一致，零值位置一致，后端回退为零。此前候选末步有 18 个参数值在转换为 BF16 后与原生不同。本次仅核验归档梯度之后的计算，官方训练与完整生成仍待验证。

Step 291440.0 ran on one RTX 4090 on cscg-qh04 for 483 seconds. Jittor 72bc5dfe0 used two batches of candidate gradients from 286553.0 after verifying that initial values, batches and gradients matched 281571.0. Gradient norms before clipping were 87.47860717773438 and 91.83349609375. Fused AdamW used learning rates of 0.0001 and 0.00005. All 336 parameter tensors after each update and all 672 final first and second moment tensors matched the native values exactly, including zero positions. No backend fallback occurred. The earlier candidate had 18 differing final parameter values after conversion to BF16. This replay covers computation downstream of the archived gradients. Official training and full generation remain open.

- 291440.0 report.json SHA-256 `4ef0643fa4fade6f9ed32459e0d59baa6120a98517eaea193d6a21cde7b3f59e`

## 第二步更新后的固定前缀 / Fixed prefix after the second update

291509.0 在 cscg-qh07 使用单张 RTX 4090，用时 609 秒。Jittor d4629a74c 载入原生归档的 336 份适配器参数，逐字节核对其与 291440.0 的第二步更新一致。对照原生 286915.0，固定前缀的 180 个位置上所有分数、零值位置和最高分词元均一致，无后端回退。此次仅覆盖固定前缀，完整生成和官方训练 L2 仍待验证。

Step 291509.0 used one RTX 4090 on cscg-qh07 for 609 seconds. Jittor d4629a74c loaded 336 archived native adapter tensors after verifying byte equality with the second update in 291440.0. All scores, zero positions and top tokens at 180 fixed-prefix positions matched native step 286915.0 exactly with no backend fallback. Full generation and official training L2 remain open.

- 291509.0 report.json SHA-256 `e2c5e0a47b2738e24ba59f04674e3fc9828d02947998cd06f7e313dbabb62666`
