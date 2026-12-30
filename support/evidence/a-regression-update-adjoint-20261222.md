# 文本与多模态回归 / Text and multimodal regression

`ff512877` · `tests/train/test_multilabel.py`

## `test_reg_llm`

使用 283961.0 的首步归档梯度和相同初值，保留 BF16 评分头。原生 285525.0（cscg-qh09，6 秒）与 [ddb6323e4](https://github.com/King-Wood-Shen/jittor/commit/ddb6323e4de6ccf983ca60b74aac7100d9cde3ae) 的 290234.0（cscg-qh04，466 秒）各使用一张 RTX 4090。裁剪范数均为 536.2437744140625，裁剪后梯度哈希相同。更新后 393 份参数及 786 份动量逐值相同，候选无回退。

The first update used archived gradients from 283961.0, identical initialization and a BF16 score head. Native step 285525.0 (cscg-qh09, 6 seconds) and Jittor ddb6323e4 step 290234.0 (cscg-qh04, 466 seconds) used one RTX 4090 each. Both clipping norms were 536.2437744140625 and the clipped gradients had identical hashes. All 393 updated parameter tensors and 786 moment tensors matched exactly with no candidate fallback.

## `test_reg_mllm`

固定 285865.0 的投影输出梯度和 LoRA 输入。287364.0 的第 26 层联合输入梯度有 11 个值不同。显式选择 cuBLAS 时，[fb095f98e](https://github.com/King-Wood-Shen/jittor/commit/fb095f98e320754c96e899e1f0230f35b7758bb9) 在带偏置的 BF16 线性层反向中保留原权重布局。290224.0（cscg-qh15，单张 RTX 4090，568 秒）通过两项 CUDA 回归。三个独立投影的输入梯度和从第 26 层传回第 25 层的七个观测均逐值一致，无回退。两项受控回放均未验证完整的 25 步训练。

With output gradients and LoRA inputs fixed to 285865.0, step 287364.0 differed at 11 values in the combined layer 26 input gradient. Under explicit cuBLAS selection, fb095f98e preserves the original weight layout for the input gradient of a biased BF16 linear layer. Step 290224.0 (cscg-qh15, one RTX 4090, 568 seconds) passed two CUDA regressions. All three individual projection input gradients and seven observations through the backward pass from layer 26 to layer 25 matched exactly with no fallback. Both controlled replays leave full 25-step training unverified.

- 285525.0 report.json SHA-256 `f6d05b3b679b00459751fe6d43f0dc05adb304b4b79eebd2c8a55f60432aa7de`
- 290234.0 report.json SHA-256 `fae09962160f3a784fb07838d0ddae47c12b5cfcead81f2f313fc0f72fc61e6f`
- 287364.0 report.json SHA-256 `06b20b96e974e831e556b38e358cead6e6206be74187bf56371634bd5e65831e`
- 290224.0 report.json SHA-256 `0c57129d172a3ed7fa975b55990483e1fd9e835e64808a46d061e5f3019768b9`
- 290224.0 regression.log SHA-256 `f37317c3423dfe7dcd1fb7dfbcc8a2e7b9041068cdc6e4ce8fbef7cd33395ee9`

## 多模态回归首批 / First multimodal regression batch

`ff512877` · `tests/train/test_multilabel.py::test_reg_mllm`

290348.0（cscg-qh04，单张 RTX 4090，1242 秒）使用 fb095f98e 对照原生 283776.0。47 处前向观测均相同，损失均为 8.112138748168945。393 份梯度共 9233920 个值，零值位置完全相同，按绝对和相对容差各 0.01 比较，超差从 283 个降至 0 个。仅第 0 层 K 投影的 LoRA B 梯度有 9 个值不同，最大绝对差 0.00048828125。六处抽样的 dropout 丢弃记录相同，随机数状态摘要不同。候选回退计数为零。原生 290678.0（cscg-qh13，单张 RTX 4090，62 秒）记录了 99 个微批、25 次更新和 30 份数值归档。完整训练对照仍待核验。

Step 290348.0 (cscg-qh04, one RTX 4090, 1,242 seconds) compared fb095f98e with native step 283776.0. All 47 forward observations matched and both losses were 8.112138748168945. Across 9,233,920 values in 393 gradient tensors, zero positions matched and the count outside absolute and relative tolerances of 0.01 fell from 283 to zero. Only nine values in the layer-zero K projection LoRA B gradient differed, with a maximum absolute error of 0.00048828125. The six sampled dropout records agreed on dropped elements but differed in random state digests. The candidate recorded zero fallbacks. Native step 290678.0 (cscg-qh13, one RTX 4090, 62 seconds) recorded 99 microbatches, 25 updates and 30 numerical archives. Full training comparison remains open.

- 290348.0 candidate-mllm.json SHA-256 `93c38eb3437c2ffc5281a8aabcac3cb09dd78420d0ebe02546052b3b1bb092fb`
- 290348.0 metrics.json SHA-256 `a1d01cc9ab4f1f24700dead9af36dcb2b2193afd50621f073e4e58d0b348b99c`
- 290348.0 boundaries682.json SHA-256 `acb8e7b791bd3bff1988b098dd014dccb6e65198670f1b1ce6a9d7600ce08377`
- 290348.0 compare666.json SHA-256 `a60032079adeccf50aca32fa047a8389e238d99343a597bb28db4b3b3a346685`
- 290678.0 report.json SHA-256 `1e36fb649fb207c52b4d66eb57d544e9878720173c57df24980aa63871beb53a`

## 第零层 K 投影 / Layer-zero K projection

`ff512877` · `tests/train/test_multilabel.py::test_reg_mllm`

原生 291214.0 在 cscg-qh06 单张 RTX 4090 上用时 23 秒，记录了 22 个中间张量并复现 283776.0 的梯度。291264.0 在 cscg-qh04 单张 RTX 4090 上用时 428 秒。使用 fb095f98e，固定原生输出梯度，分别读取和重新计算 LoRA A 输出，得到的 LoRA B 权重梯度与原生完全一致，均与之前全模型候选相差 9 个值，回退为零。连续训练 290749.0 前 8 个微批损失相同，第 8 个微批累计梯度的零值位置有 56 处不同，断言失败。训练 L2 未通过。

Native step 291214.0 recorded 22 intermediate tensors and reproduced the gradients from 283776.0 in 23 seconds on one RTX 4090 on cscg-qh06. Step 291264.0 used fb095f98e on one RTX 4090 on cscg-qh04 for 428 seconds. With the native output gradient fixed, both archived and recomputed LoRA A activations yielded the exact native LoRA B weight gradient. Both differed from the earlier full-model candidate in nine values, with no fallback. In continuous training, 290749.0 matched eight microbatch losses but failed the accumulated gradient assertion at microbatch eight with 56 mismatched zero positions. Training L2 remains open.

- 291214.0 report.json SHA-256 `ccf22bc1e1926a62009d1cce32acd3f22190f8e9b50c78a3b6ac4e864c17ea61`
- 291264.0 report.json SHA-256 `f289ab542c7e85581ab06c969a4482a643a7fec35b7ec1ff335803e02e904f72`

## 文本回归的局部反向传播 / Local backward pass for text regression

`ff512877` · `tests/train/test_multilabel.py::test_reg_llm`

291289.0 与 291300.0 各使用 cscg-qh04 的一张 RTX 4090。原生用时 16 秒，每个微批保存 43 个中间张量。候选用时 548 秒，使用 a8cdef2c0 和原生第 15 层 QKV 输出梯度。两个微批的输入归一化、QKV 汇总梯度、残差梯度，以及第 14 层 gate 和 up 两路输出梯度与 LoRA B 累积权重梯度共 14 项逐值一致，无回退。对比此前完整候选 290901.0 的第二微批，两路累积梯度仍分别有 136 和 143 个值不同。此回放未覆盖产生 QKV 输出梯度的注意力反向传播，训练 L2 仍待验收。

Steps 291289.0 and 291300.0 each used one RTX 4090 on cscg-qh04. Native capture took 16 seconds and saved 43 tensors per microbatch. The candidate used a8cdef2c0 and native gradients at layer 15 QKV outputs for 548 seconds. All 14 observations across two microbatches matched exactly with no fallback. These covered input normalization, the summed QKV gradient, the residual gradient, and the output and accumulated LoRA B weight gradients for the layer 14 gate and up projections. The two accumulated gradients differed from the earlier full candidate run 290901.0 at 136 and 143 values after microbatch two. Attention backward producing the QKV gradients remains outside this replay. Training L2 remains open.

- 291289.0 report.json SHA-256 `b8ca97209996d19061dd8ad6f53551a0281288caa77a4631f5b0621b227df1f1`
- 291300.0 report.json SHA-256 `3c42ac357f4e3e294e51466603d977e28e33ee753cabbb0b1ceb5973f6ee632a`

## 重复注意力头的梯度归约 / Gradient reduction across repeated attention heads

`ff512877` · `tests/train/test_multilabel.py::test_reg_mllm` · `tests/train/test_multilabel.py::test_reg_llm`

两次受控回放各用 cscg-qh06 的一张 RTX 4090，均无后端回退。多模态回归 291482.0 用时 507 秒。Jittor d4629a74c 使用 291359.0 保存的 K 梯度，按顺序归约六个重复头，经过旋转位置编码反向传播后，首层 K 投影输出梯度及 LoRA B 权重梯度均与原生逐值一致。此前候选 290348.0 的 9 处差异在此回放中消失。文本回归 291481.0 用时 580 秒。Jittor 8cdef2c0b 对照 291431.0 的第 15 层记录，两批共 20 项中 18 项逐值一致。仅 K 投影输出梯度分别有 2 个和 1 个值不同，最大绝对误差为 3.814697265625e-6，零值位置一致。两项连续训练 L2 均待验证。

Each controlled replay used one RTX 4090 on cscg-qh06 without backend fallback. Multimodal step 291482.0 took 507 seconds. Jittor d4629a74c reduced six repeated heads in order using the saved K gradient from 291359.0. After rotary embedding backward, both the first layer K projection output gradient and the LoRA B weight gradient matched the native tensors exactly. This resolved the nine differences seen in 290348.0 within the replay. Text step 291481.0 took 580 seconds. Jittor 8cdef2c0b matched 18 of 20 observations from layer 15 in 291431.0 exactly. Only the K projection output gradients differed, at two values in the first microbatch and one in the second. The maximum absolute error was 3.814697265625e-6 and zero positions matched. Training L2 remains open for both nodes.

- 291359.0 report.json SHA-256 `8cc5bf45af1c5920eadb40d7208c6ec194edba33358e9c436a739c37626f0502`
- 291482.0 report.json SHA-256 `f2487706924953a58cec4b1435db4462b8d2864a1f6e2c62393855256a89da19`
- 291431.0 report.json SHA-256 `d08cf19a82cea5a16c67a029059f4d2a7ad2a53bbc97b92f67a1ad8f7acec223`
- 291481.0 report.json SHA-256 `b7e536bea34f6c1f4eb1c888e7187fce0c3903bf0c0121e4bbb29a6b0bf244c4`

## 第四步 AdamW 更新 / Fourth AdamW update

文本和多模态回归均从第 3 步状态及第 16 个微批累积的梯度回放。旧诊断将 BF16 分类头的一阶与二阶矩恢复为 FP32，复现了两组旧候选的参数差异。按参数类型恢复双矩后，直接使用原生裁剪梯度和在候选端执行裁剪两种方式均逐值匹配原生。每个配置核验了 393 个参数及 786 个矩张量。候选后端回退为零。本次只验证独立更新，连续训练 L2 仍待验证。

Both text and multimodal regression replays used the state after step 3 and accumulated gradients from microbatch 16. Restoring the BF16 classifier’s two moments as FP32 reproduced the earlier diagnostic’s parameter differences. Restoring the moments in each parameter’s dtype matched the native update exactly with both native and candidate gradient clipping. Each configuration covered 393 parameter tensors and 786 moment tensors. The candidate recorded zero backend fallbacks. Continuous training L2 remains open.

| Step | Host · RTX 4090 | Time | report.json SHA-256 |
|---|---|---|---|
| 292490.0 | cscg-qh07 · 4 | 00:00:07 | `5895062caad6b323c1f283eb66e2ec180628d2ca3b8236f0eb7fc2c3c6dea420` |
| 292492.0 | cscg-qh04 · 0 | 00:08:43 | `e7924e21336e0f05841a443aba580f64b56ab777cadd949df12b67d7c5c8944e` |
