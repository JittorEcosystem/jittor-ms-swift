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

## 合并导出与推理 / Merge, export and inference

`tests/export/test_quant.py::test_lora_merge_export_minimal` · `ff512877`

使用 280799.0 和 290243.0 分别保存的两步训练结果，每端 336 份适配器张量。290829.0 完成原生推理，候选在解码时缺少 CUDA 扩展的转置接口。修复 [cd56cd037](https://github.com/King-Wood-Shen/jittor/commit/cd56cd037a81877d8878e5ce25bf376669604231) 后，291267.0 在 cscg-qh04 的一张 RTX 4090 上用时 1440 秒，两项转置回归通过。按原例调用合并导出与候选推理，复用原生回复。双方各自的导出文件摘要与 290829.0 一致。290 份合并权重共 494032768 个有限值，其中 2 个值不同，最大绝对差 3.814697265625e-6，绝对与相对容差各 0.01 时无超差，零值位置一致。唯一输入及生成回复的摘要均相同，后端回退为零。分段对照未记录逐词元分数，不增加整例验收数。

Each side used 336 adapter tensors saved after two training steps in 280799.0 and 290243.0. Native inference completed in 290829.0, where candidate decoding encountered a missing CUDA extension transpose method. With cd56cd037, step 291267.0 passed both transpose tests in a 1,440-second run on one RTX 4090 on cscg-qh04. The replay used the original merge, export and candidate inference calls and reused the saved native response. Each exported file matched its own earlier hash from 290829.0. Of 494,032,768 finite values across 290 merged tensors, two differed, with maximum absolute error 3.814697265625e-6. All met absolute and relative tolerances of 0.01 and zero positions matched. The single input and generated response had matching hashes across backends, with no fallback. This staged comparison did not capture per-token scores and leaves the full acceptance count unchanged.

- 291267.0 native.json SHA-256 `754651e312802d2aef097c191727f719070e77400214c47f054095f34c486abd`
- 291267.0 candidate.json SHA-256 `e41afdf6071c941db6aa0946409fc88ca7b7b4fe7cf271582d3c969545c3b925`
- 291267.0 comparison.json SHA-256 `f0c59d2035649d14b1030b13d857c7dde59d08dd94be7339845ba09f91058947`
- 291267.0 regression.log SHA-256 `4e65784d540c7025d955f92e31963a745b7a9dbadb7fb9bbc703d7274f6c56af`

## 生成分数 / Generation scores

291451.0 在 cscg-qh04 的一张 RTX 4090 上用时 1411 秒。沿用两端各自的两步训练参数和合并权重，核对 291267.0 的权重、输入和回复摘要。在原例生成调用中逐次记录末位置分数。155 个生成词元、每步输入摘要和全部 155 × 151936 个有限分数均一致，最大绝对差为零，候选无框架回退。291459.0 的原生恢复通过，旧候选 234003.0 的 336 份优化器状态中有 6 份只记录了 1 步，另 330 份记录了 2 步。更新后的候选检查点仍待核验，整例计数未变。

Step 291451.0 ran for 1,411 seconds on one RTX 4090 on cscg-qh04. Each side used its own two-step training parameters and merged weights. Weight, input and response digests matched the respective records from 291267.0. The original generation call captured last-position scores at every step. All 155 generated tokens, input digests and 155 × 151936 finite scores matched exactly, with zero maximum absolute error and no candidate fallback. Native restoration passed in 291459.0. Six of the 336 optimizer states in the older candidate checkpoint from 234003.0 recorded one step and the other 330 recorded two. Recovery of the updated candidate checkpoint remains open. The full acceptance count is unchanged.

- native.npy and candidate.npy SHA-256 `6c1dd16ebeda2e0a3c46450551f1f2058186edce3f5593dd110bd6287e5dd144`
- 291451.0 comparison.json SHA-256 `e6e43778f7a15d174460a33bbfc442bcdc0415cfd2bc4cbc71a7e652c4d42e41`
- 291451.0 native.json SHA-256 `0182682fd022992eba9d6ab6d34712eee36185a3efb5526281c315172953f5af`
- 291451.0 candidate.json SHA-256 `c1022e7c79b7e5f05576013405aed78eec0d50335c98d74e97a30a6efcb5f1ea`

## AdamW 状态恢复 / AdamW state restoration

原生 291459.0 在同一作业中先从 233605.0 的原始检查点成功恢复，随后旧候选检查失败。290243.0 的临时检查点已清理。291526.0 使用该步的归档梯度重建状态，336 份适配器参数和 672 份动量与训练归档逐值一致，但从 CPU 读回后载入 CUDA 优化器时设备检查未通过。

[9ba0df146](https://github.com/King-Wood-Shen/jittor/commit/9ba0df14625ecaebe16337b4c2092fae7b22ae41) 按目标参数的设备恢复动量。291729.0 在 cscg-qh04 的一张 RTX 4090 上用时 456 秒，两个 CUDA 回归测试通过。复用上述重建档的四份文件，336 份参数和全部 672 份动量在 CUDA 上逐值一致，调度器恢复到第 2 步，两组学习率为零，重复恢复随机状态得到相同样本，后端回退为零。本次只验证重建状态的读回，未恢复已清理的原档，未执行额外训练步，整例验收状态不变。

In step 291459.0 the native restore from the original checkpoint of 233605.0 succeeded before the older candidate check failed. The temporary checkpoint from 290243.0 was no longer available. Step 291526.0 reconstructed the state from archived gradients. All 336 adapter tensors and 672 moment tensors matched the training archives, but loading the CPU snapshot into the CUDA optimizer failed the device check.

Jittor 9ba0df146 restores moments on each destination parameter’s device. Step 291729.0 took 456 seconds on one RTX 4090 on cscg-qh04 and passed two CUDA regression tests. Using the same four reconstructed files, all 336 parameters and 672 moments matched exactly on CUDA. The scheduler returned to step 2 with both learning rates at zero. Repeated RNG restoration reproduced the sample. No backend fallback occurred. This verifies reconstructed state only. The original candidate snapshot was unavailable and no further training step was run. Full acceptance remains open.

- 291729.0 candidate.json SHA-256 `1724b0d063b1e9509a1f414f0fd60c5c712203fac5202dbd8787317552e8c525`
- 291729.0 regression.log SHA-256 `5849d6d75891ca8a31175a58b7e07c7ff3e0c55d7bfeb954adefbf6074b707fa`
