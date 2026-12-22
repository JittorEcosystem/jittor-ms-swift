# LoRA 合并前的优化器验证 / Optimizer replay before LoRA merge

`ff512877` · `tests/export/test_quant.py::test_lora_merge_export_minimal`

单卡回放复用 285026.0 的第一批候选梯度及 280799.0 的第二批原生梯度。原生 285630.0（cscg-qh04，5 秒）作为对照。[ddb6323e4](https://github.com/King-Wood-Shen/jittor/commit/ddb6323e4de6ccf983ca60b74aac7100d9cde3ae) 在 287357.0（cscg-qh10，491 秒）通过两项归约回归，两次范数和裁剪后的梯度哈希均匹配，但第二步结束时动量仍有 982,451 个值不同，严格断言失败。

290127.0（cscg-qh15，459 秒）的 079c88bdc 通过非零动量回归，672 份动量全部对齐，第二步仍有 764,648 个参数值不同，参数断言失败。

[72bc5dfe0](https://github.com/King-Wood-Shen/jittor/commit/72bc5dfe091254e706fd8b07b6c8a538a65b2db7) 在融合 AdamW 路径中先舍入新梯度项，再用融合乘加累积已有动量，并在偏置校正时先将幂舍入为 FP32。290211.0（cscg-qh15，468 秒）通过偏置校正回归。两次更新各 336 份参数和最终 672 份动量与原生逐值一致，无后端回退。每个回放 Step 各用一张 RTX 4090。该诊断未覆盖第二批反向、合并或导出，完整 L2 待验。

The replay used first-batch candidate gradients from 285026.0 and second-batch native gradients from 280799.0. Native step 285630.0 (cscg-qh04, 5 seconds) supplied the reference. On 287357.0 (cscg-qh10, 491 seconds), ddb6323e4 passed two reduction regressions. Both norms and clipped gradient hashes matched. The strict comparison failed on 982,451 moment values after update two.

Step 290127.0 (cscg-qh15, 459 seconds) with 079c88bdc passed the nonzero-state regression and matched all 672 moment tensors. The parameter assertion failed on 764,648 values at update two.

In fused AdamW, 72bc5dfe0 rounds the incoming gradient term before accumulating the prior moment with a fused multiply-add. Bias correction rounds the power to FP32 before subtraction. Step 290211.0 (cscg-qh15, 468 seconds) passed the bias-correction regression. All 336 parameter tensors after each update and all 672 final moment tensors matched exactly with no backend fallback. Each replay used one RTX 4090. The second backward pass, merge and export are outside this diagnostic. Full L2 remains open.

- 285630.0 report.json SHA-256 `771107a2c47ee771250f3443f847a36b7a15abe8197a6eb33adeb92c43e1722c`
- 287357.0 report.json SHA-256 `53be5005a99ea8a8b2c30c5802f0cc42278cc36b8d150b924b70461b7d0bb00e`
- 287357.0 regression.log SHA-256 `b4d04173900b0c7499a4b7bc192c9727f6ba8f52854f2c7daf8dbec6657c981c`
- 290127.0 report.json SHA-256 `d4f2e75c62403f232aae474fe5b7ec90a196b5ddb47be4f42d286512ab7b9327`
- 290127.0 regression.log SHA-256 `0446e35b0a37d07b9d8553ab872a373fe29f728fec6acc91f8bbc7bd520e0d14`
- 290211.0 report.json SHA-256 `0e485ad0f78a9fd11ad54ab591927772fe8603f3ea48f95ec550dc7b30291b9f`
- 290211.0 regression.log SHA-256 `b76573ca4e947b1c61f1eae43545c1e03d4cf6a72825d9198bf05949d076d0bb`

## 连续两批训练 / Two consecutive training batches

`tests/export/test_quant.py::test_lora_merge_export_minimal` · `ff512877`

290243.0（cscg-qh04，单张 RTX 4090，1529 秒）使用 [96f5a7508](https://github.com/King-Wood-Shen/jittor/commit/96f5a75084cb370b9cb6d3a65c6669aa024f8dd6)，读取原例训练参数，复用原生 280799.0 初值，仅在首批前设置 CUDA 种子 42。两批输入和损失均一致，损失为 0.9942354559898376 和 2.07731032371521。首批梯度和首次更新的参数逐值相同。第二批梯度、末步参数和 672 份动量中分别有 42、39、64 个值不同。八组对照的零值位置均一致，绝对和相对容差各 0.01 下无超差，无框架回退。该对照只覆盖合并前的训练，合并导出仍待核验。

Step 290243.0 (cscg-qh04, one RTX 4090, 1,529 seconds) used 96f5a7508 with the original training arguments, initial parameters from native step 280799.0 and CUDA seed 42 set only before the first batch. Both inputs and losses matched. Losses were 0.9942354559898376 and 2.07731032371521. First-batch gradients and the first updated parameters were identical. The second gradients, final parameters and 672 moment tensors had 42, 39 and 64 differing values respectively. All eight comparisons had matching zero positions and no values outside absolute and relative tolerances of 0.01. There were no framework fallbacks. Merge and export remain unverified by this training comparison.

- 280799.0 receipt.json SHA-256 `4190e07431cd0bc6d5c950fc02d969e2a41f8ed7d104c12c876baec4a534ca24`
- 290243.0 receipt.json SHA-256 `064d4133ffb3e537f6f468fe88816f799361e354fa56fc8a23fef6fdd7d76cd6`
