# 分类首批 CUDA 对照 / First-batch CUDA classification checks

上游与两组测试均固定在 `ff512877`。以下为单张 RTX 4090 的阶段性结果，两例的完整训练 L2 均待验证。

Both checks used upstream `ff512877` on one RTX 4090 each. Full training L2 remains open for both tests.

## InternVL2-1B

`tests/train/test_cls.py::test_mllm` 使用相同首批输入、原生的 337 份初值与 eager 注意力。候选使用 Jittor `9f69f51bf`，启用低精度 log-softmax、按 warp 归约的 softmax 反向和分组注意力梯度归约。286942.0 在 cscg-qh04 的 2 号卡运行 16 分 32 秒。损失为 0.9850921630859375，与 280332.0 一致。337 份梯度的 4,400,896 个值全部匹配，70 处前反向张量也与 285988.0 一致。后端回退为零，观测止于首次优化器更新之前。

The replay of `tests/train/test_cls.py::test_mllm` shared the first batch, 337 native initial tensors and eager attention. Jittor `9f69f51bf` enabled low-precision log-softmax, warp reduction in softmax backward and ordered grouped-head gradient accumulation. Step 286942.0 took 16 min 32 s on cscg-qh04 GPU 2. Loss matched 280332.0 at 0.9850921630859375. All 4,400,896 values in 337 gradients matched, as did 70 forward and backward tensors against 285988.0. There were no backend fallbacks. Capture stopped before the first optimizer update.

## ModernBERT

`tests/train/test_cls.py::test_bert` 使用 Jittor `48f74707e` 的可选无偏置 LayerNorm 训练路径。286948.0 在 cscg-qh04 的 7 号卡运行 12 分 41 秒，三项 CUDA 回归通过，后端回退为零。对照 285241.0，嵌入归一化和首层 QKV 投影的输入与输出均一致。230 处中仍有 226 处不同，首差为第 0 层注意力输出投影的输入。

Step 286948.0 used the optional bias-free LayerNorm training path in Jittor `48f74707e` for `tests/train/test_cls.py::test_bert`. It ran for 12 min 41 s on cscg-qh04 GPU 7 and passed three CUDA regression cases with zero backend fallbacks. Embedding normalization and the first QKV projection matched 285241.0 at both input and output. Of 230 observations, 226 still differed, starting at the input to the layer 0 attention output projection.

## 摘要 / SHA-256

- 286942.0 report.json `096edf59aee61842f8c9ce1fd0ba20f53cc34905172c976c436893a7b42e005e`
- 286942.0 candidate.log `a523144bec73f91752ffd1fb3139d4b88683fb9833a4ea622acee9bca49c84ab`
- 286948.0 report.json `b2471b6d46b8b0766ce5581b5260c23be3589791db0beb7babae62383645687a`
- 286948.0 regression.log `ea283d30846830c2deb1d4506296f69b51120850c391cb80d630efdbd69ef243`
- 285241.0 report.json `5a5c3a42cb53d0d0aed776ce20257dabae3ad776e12c0510b909bbf60db9580d`

## InternVL2 首次更新 / First InternVL2 update

在相同的 337 份初始参数和 eager 注意力下，原生 285145.0 与 Jittor `9f69f51bf` 的 287166.0 均使用 cscg-qh10 单张 RTX 4090，分别耗时 23 秒和 916 秒。四个微批的输入、损失和每次累积后的梯度完全相同，共核对 17,603,584 个梯度值。首批梯度复用 280332.0 的归档。首次 AdamW 更新后，337 份参数及 674 份矩估计均满足绝对、相对容差各 0.01，零值位置一致。候选后端无回退。此回放止于首次更新，尚未验证全部 62 步。

Native step 285145.0 and Jittor `9f69f51bf` step 287166.0 used the same 337 initial tensors and eager attention on one RTX 4090 each on cscg-qh10. They took 23 and 916 seconds respectively. Inputs, losses and accumulated gradients matched exactly across four microbatches, covering 17,603,584 gradient values. The first gradient reference came from 280332.0. All 337 parameters and 674 moment tensors met absolute and relative tolerances of 0.01 with matching zero positions after one AdamW update. There were no candidate backend fallbacks. This replay covers one update of 62.

| 更新后 / After update | 不同值数 / Unequal values | 最大绝对差 / Max absolute error |
|---|---:|---:|
| Parameters | 2,189,449 | 1.90735e-6 |
| First moment | 2,433,000 | 4.15975e-6 |
| Second moment | 2,433,000 | 1.25314e-7 |

- 285145.0 report.json SHA-256 `427b6d1888c1b021721d8b84e0f97fe76df75fc55f5a2f5c661666b6d50a7028`
- 287166.0 report.json SHA-256 `58798bde95266c941323d4d4ba4bbe7f6cae07f88ceb2a7f2356a3a7f6e44310`
- 287166.0 candidate.log SHA-256 `a0576c1f26ba8d591045a1ace1be17609e6610490ea1d1f730955014df1626ac`
- 287166.0 compare1021.txt SHA-256 `50a6a288f35b0a6320105a84da36afa4238e58d1a8ba81b8e64cc6b432240fd3`

## InternVL2 裁剪与融合 AdamW / Clipping and fused AdamW

287221.0 在 cscg-qh04 单张 RTX 4090 上用时 486 秒。原生梯度范数为 120.73714447021484，候选为 120.73713684082031，相差一个 FP32 最小表示间隔。裁剪后梯度逐值一致，但首次更新有 337,927 个参数值和 860,488 个二阶矩值不同。

287245.0 在同节点单张 RTX 4090 上用时 479 秒。Jittor `28878250b` 调整二阶矩计算顺序，并在更新参数时使用舍入前的矩估计。两项 CUDA 回归通过。复用 287221.0 已裁剪的梯度，与 285145.0 对比，337 份参数和 674 份矩估计均逐值一致，无后端回退。本次仅复核首次更新，完整 62 步仍待验证。

Step 287221.0 took 486 seconds on one RTX 4090 on cscg-qh04. The native and candidate gradient norms were 120.73714447021484 and 120.73713684082031, one FP32 ULP apart. Clipped gradients matched exactly. The first update differed in 337,927 parameter values and 860,488 second moment values.

Step 287245.0 took 479 seconds on one RTX 4090 on the same host. Jittor `28878250b` changed the second moment evaluation order and used unrounded moments for the parameter update. Two CUDA regression tests passed. With the clipped gradients saved by 287221.0, all 337 parameter tensors and 674 moment tensors matched 285145.0 exactly with no backend fallback. This checks only the first update of 62.

- 287221.0 candidate.json SHA-256 `540fd8fbeaf5f9c753919659fcd5badfb5d2c7438b741b5ae126e9a7db0e4fd5`
- 287245.0 candidate.json SHA-256 `29a30b3a786047d32a498099e114dd250025e11b140e2016c5e47ca19409ecd8`
- 287245.0 regression.log SHA-256 `0586af13632f5b4a4fea086b6cfd4e18fbefc00f4cbef5709bef580ac41a19a5`

## InternVL2 第 30 微批的注意力反向 / Attention backward on microbatch 30

第 23 层的 FP32 Softmax 反向输入有 33712 行，每行 1204 个值。292522.0 检查了 24 种 CUDA 归约和减法组合，只有每块 256 线程、每次连续累加四个乘积并使用融合乘减的组合与原生逐值一致。[候选 de5cbf06e](https://github.com/King-Wood-Shen/jittor/commit/de5cbf06e531fddeaaf835f75c90f1d3686f97c7) 在启用有序反向时覆盖宽度大于 1024、不超过 2048 且能被 4 整除的 FP32 行。292531.0 通过新增 CUDA 回归，独立回放的 8 个张量哈希与 292500.0 的原生记录一致，另 15 个数组逐值一致，包括原先有 3 处差异的 K 投影梯度。后端回退为零。该检查仅覆盖独立注意力计算，完整训练 L2 仍待验证。

Layer 23 used 33,712 rows of 1,204 values for FP32 softmax backward. Of 24 CUDA reduction and subtraction variants in step 292522.0, only 256 threads per block, four adjacent products per iteration and fused subtraction reproduced every native value. With ordered backward enabled, the change covers FP32 widths divisible by four in (1024, 2048]. Step 292531.0 passed the new CUDA regression. Eight tensor hashes matched the native record from 292500.0 and 15 other arrays matched exactly, including the key projection gradient that previously differed at three positions. The isolated attention replay recorded zero backend fallbacks. Full training L2 remains open.

| Step | Host · RTX 4090 | Time |
|---|---|---|
| 292522.0 | cscg-qh04 · 6 | 00:00:04 |
| 292531.0 | cscg-qh04 · 1 | 00:09:04 |

292531.0 · candidate.json SHA-256 `ad56355a1d0df0e99bf536bf66c7885236c445134430151c92a8a9d5300387c7`

## InternVL2 第 30 至 32 微批 / Microbatches 30–32

292553.0 在 cscg-qh04 的一张 RTX 4090（物理卡 5）上运行 999 秒。从第 7 步的原生参数和第 29 微批的累积梯度恢复后，候选 de5cbf06e 连续回放三个微批。三个损失、每批 28 处前反向观测和每批 4400896 个累积梯度值均与原生逐值一致，未发生后端回退。第 30、31 微批参考 291490.0，第 32 微批梯度参考 291038.0。第 8 步参数更新与后续训练仍待验证。

Step 292553.0 took 999 seconds on one RTX 4090 (GPU 5, cscg-qh04). Candidate de5cbf06e restored native parameters after update 7 and accumulated gradients after microbatch 29. All three losses, 28 forward and backward observations per microbatch and all 4,400,896 accumulated gradient values per microbatch matched exactly, with zero backend fallbacks. Step 291490.0 supplied the references for microbatches 30 and 31 and step 291038.0 supplied the gradients for microbatch 32. Update 8 and subsequent training remain open.

292553.0 · report.json SHA-256 `f7fdf9836d55c335980ecd46fcd2e23dd9f40dd5ccf8235a2ec92d8fcff7a42d`

## InternVL2 第 33 至 40 微批 / Microbatches 33–40

原生 292664.0 从第 8 步恢复，第 10 步参数和两组动量均与 290430.0 逐值一致。候选 292668.0 在 cscg-qh04 单张 RTX 4090 上用 1064 秒完成两段回放，分别从原生第 8 和第 9 步参数开始。第 33 至 40 微批的损失、每批 28 处前反向观测及每批 4400896 个累积梯度值均逐值一致，后端回退为零。候选 de5cbf06e 的这次回放未执行第 9 和第 10 步优化器更新，完整训练仍待验证。

Native step 292664.0 resumed from update 8 and matched the parameters and both moment tensors from 290430.0 at update 10. Candidate de5cbf06e ran two segments in step 292668.0 on one RTX 4090 on cscg-qh04 in 1,064 seconds, starting from native parameters after updates 8 and 9 respectively. All eight losses, 28 forward and backward observations per microbatch, and all 4,400,896 accumulated gradient values per microbatch matched exactly with zero backend fallbacks. The candidate replay omitted optimizer updates 9 and 10. Full training remains open.

292668.0 · report.json SHA-256 `f39f6ab90fa81d12cb10c8b3d8c343362e9bc17a42e0d510d88f41d1e617bd40`

## InternVL2 第 9、10 步优化器更新 / Optimizer updates 9 and 10

292726.0 使用 2f27558b9，在 cscg-qh04 单张 RTX 4090 上耗时 471 秒。从 291038.0 第 8 步的参数和两组动量恢复，使用 292664.0 和 290430.0 归档的原生累积梯度，连续执行梯度裁剪和融合 AdamW 更新。两步各 337 个参数张量及其一阶、二阶矩均与原生逐值相同，后端回退为零。该诊断与 292668.0 的分段反传分开执行，完整训练仍待验证。

Step 292726.0 ran 2f27558b9 on one RTX 4090 on cscg-qh04 for 471 seconds. Starting with parameters and moments from update 8 in 291038.0, it applied gradient clipping and fused AdamW twice using archived native gradients from 292664.0 and 290430.0. All 337 parameter tensors and both moments matched exactly after each update with zero backend fallbacks. This diagnostic ran separately from the segmented backward replay in 292668.0. Full training remains open.

292726.0 · report.json SHA-256 `737c012a9d33dd2b3d423686bb56f072da4b1aaa9e54254fb238fa348991a2c1`
