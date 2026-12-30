# A 组 SFT 原例 / A-group SFT originals

固定上游 / Fixed upstream: [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。[原始测试 / Original tests](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)。

## 中文

下列两个精确官方节点的独立原生 PyTorch 与 Jittor 候选均在各自单张 NVIDIA RTX 4090 上通过未修改断言的原始 pytest，每侧每节点 1 通过、0 失败、0 错误、0 跳过。候选使用实际 CUDA，后端回退为零。旧失败与独立数值失败原件保留，官方功能通过不代表数值阶段通过。

| 原始节点 | 已验证流程与状态 | 数值缺口 |
|---|---|---|
| `tests/train/test_sft.py::test_resume_from_checkpoint` | 两段 CUDA 训练，从 checkpoint-5 恢复到 checkpoint-10，随后推理；336 个 adapter 张量有限且发生更新。L1 及原例恢复范围 L3 通过。 | 同一 adapter、同卡、26-token 的冻结 BF16 logits 比较仍失败：atol=rtol=0.01，121512/151936 元素超限，最大绝对误差 0.46875。未授予 L2。 |
| `tests/train/test_sft.py::test_template` | 三轮、75 步训练，15 个 checkpoint 保存 adapter、optimizer、scheduler、RNG 和 trainer state；336 个 adapter 张量有限且发生更新，完成合并后推理。L1 及原例训练/状态范围 L3 通过。 | 同一合并权重、同卡、21-token 的冻结 logits 比较失败：atol=rtol=0.01，68804/151936 元素超限。RoPE 首差异仍在定位；原始首 batch loss/gradient 对照未完成。 |

两个原例均无性能断言或明确的该节点性能要求，L4 不适用；作业耗时只用于调度，不计性能通过。模板原例没有恢复断言，不外推恢复支持。上述限定功能/状态结果不使完整 A 组或完整官方单测清单结项。原始 JUnit、checkpoint、输入/资产/源码身份和数值数组均在仓外保存。

## English

Independent native PyTorch and Jittor runs passed the unchanged official pytest for each exact node above, each using one NVIDIA RTX 4090: one pass and zero failures, errors or skips per backend/node. Candidate execution used CUDA with zero backend fallback. Historical workflow and numerical failures remain retained.

`test_resume_from_checkpoint` completed two CUDA training segments, resumed checkpoint 5 to checkpoint 10 and ran inference. All 336 adapter tensors were finite and changed. Bounded L1 and original resume L3 pass. Its frozen same-adapter, same-card, 26-token BF16 logit comparison fails at atol=rtol=0.01: 121512/151936 elements exceed tolerance, maximum absolute error 0.46875; L2 is not accepted.

`test_template` completed three epochs and 75 steps, saved 15 checkpoints with adapter, optimizer, scheduler, RNG and trainer state, updated all 336 finite adapter tensors and completed merged inference. Bounded L1 and original training/state L3 pass. The same-merged-weight, same-card, 21-token logit comparison fails at atol=rtol=0.01 with 68804/151936 elements over tolerance. The first RoPE difference remains under investigation; original first-batch loss/gradient parity is unfinished.

Neither original has a performance assertion or an explicit node-specific performance requirement; L4 is not applicable. Runtime is scheduling evidence only. The template original has no resume assertion, so its result does not grant resume coverage. These bounded stages do not complete the full A-group or official inventory. Raw JUnit, checkpoints, identity evidence and numerical arrays are retained outside the repository.

## test_template · 2026-12-19 · 冻结前向复核 / Frozen forward check

候选 `278238.0` 在 cscg-qh04 单张 RTX 4090（卡 0）运行 20 分 33 秒。使用 [Jittor db262668e](https://github.com/King-Wood-Shen/jittor/commit/db262668e47e1c407fd2691fc79366ad7615a2d4)，恢复原生 `234571.0` 第 75 步合并权重，核对分词器及原 21 个 token 和掩码。BF16 前向的末位结果按历史格式保存为 FP16，与 `247053.0` 的原生数组逐位一致。全部 151,936 个值有限，最大绝对误差为 0，回退为零。另用 `246757.0` 保存的首层归一化输出复核 Q、K、V 投影，18,816、2,688、2,688 个元素分别全部相同。

此前两次比较分别有 68,804 和 73,448 个超差值。保留同卡失败记录。本次复用不同作业、不同物理卡的原生输出，未满足旧比较器的同作业同卡要求。首批损失、梯度和独立训练轨迹仍未对齐，维持原 L1/L3。

Candidate `278238.0` ran on one RTX 4090 (GPU 0, cscg-qh04) for 20 min 33 s. Jittor `db262668e` used the restored step-75 merged weights from `234571.0`, with the original tokenizer, 21 tokens and mask verified. The BF16 forward result, stored as FP16 in the historical format, matched all 151,936 finite last-position values from native `247053.0` bit for bit. Maximum absolute error and fallback count were zero. With the saved first-layer normalization output from `246757.0`, Q, K and V matched all 18,816, 2,688 and 2,688 elements respectively.

The historical same-card comparisons with 68,804 and 73,448 outliers remain recorded. This cross-job, cross-GPU check does not meet the original comparator's placement requirement. First-batch loss, gradients and independent training trajectories remain open. L1/L3 are unchanged.

| SHA-256 | 摘要 / Digest |
|---|---|
| 权重 / Weights | `c6dfcf093a28be7ca4bdf75bd398071b69b0de8a3d9f3d0ca8213bb7ac4c710e` |
| 输入合同 / Input contract | `75dc76f6d36984a7abdaceb7d001afae567bdfda8bc154cbbe43c4df06f5f0cc` |
| 两端数组 / Both arrays | `8f6d7e8642253ee6533c4bb984e86adf48b7305bc7c320ddc82f9ffe91b7ed94` |
| 回执 / Receipt | `ffb3e159a8737b825efcce923b29c335379f21fbb6ef81ec8760d47ec1c39e0c` |

## test_resume_from_checkpoint · 2026-12-19 · 同适配器复核 / Shared adapter check

`278252.0` 在 cscg-qh04 单张 RTX 4090（卡 1）耗时 18 分 47 秒。[Jittor db262668e](https://github.com/King-Wood-Shen/jittor/commit/db262668e47e1c407fd2691fc79366ad7615a2d4) 通过固定 Swift 加载器读取原生第 10 步适配器，核对 8 个文件及 26 个输入 token。BF16 前向按原格式保存 FP16 数组，与原生 `245832.0`（卡 6）全部 151,936 个有限值逐位相同。最大绝对误差和回退次数均为零。

保留原同卡比较的 121,512 个超差记录。本次跨作业跨卡，未满足原比较器的同作业同卡要求，也未比较两端独立训练所得适配器。原 L1/L3 不变。

Step `278252.0` took 18 min 47 s on one RTX 4090 (GPU 1, cscg-qh04). Jittor `db262668e` loaded the native step-10 adapter through the pinned Swift loader and verified eight files and 26 input tokens. All 151,936 finite values of the BF16 forward, stored as FP16 in the original format, matched native `245832.0` (GPU 6) bit for bit. Maximum absolute error and fallback count were zero.

The original same-card comparison with 121,512 outliers remains recorded. This cross-job, cross-GPU check did not satisfy the original placement requirement or compare independently trained adapters. L1/L3 are unchanged.

| SHA-256 | 摘要 / Digest |
|---|---|
| 适配器 / Adapter | `4ec787264ddabfd3ade33af9aebde75a0779058aadb5d77faddf880bd9444801` |
| 输入合同 / Input contract | `229bb40a3297f2cb397d87ecf05516651b12871bf400cf12ce80a4f444b62bb0` |
| 两端数组 / Both arrays | `37a59a369f08fd8f684485c03ad47d9c1c0cd259e697fa61d017d697f84a104b` |

## 2026-12-19 · 同作业同卡配对 / Paired checks in one allocation

`278277.0` 在 cscg-qh04 单张 RTX 4090（卡 1）上分别启动独立 PyTorch 和 Jittor 进程，使用上述第 10 步适配器和第 75 步合并权重。两份原比较器均通过同作业、同物理卡、注意力实现及全量数值检查。每项 151,936 个末位值均有限，最大绝对误差为零，原绝对及相对容差均为 0.01。此次仅确认共享权重的推理一致，未重跑训练，未新增完整节点。

Step `278277.0` ran independent PyTorch and Jittor processes on a single RTX 4090 (GPU 1, cscg-qh04) with the step-10 adapter and step-75 merged weights above. Both original comparators passed the job, physical GPU, attention implementation and full array checks. Each comparison covered 151,936 finite last-position values with zero maximum absolute error at the original absolute and relative tolerances of 0.01. This covers inference with shared weights only. Training was reused and full-node counts are unchanged.

| 节点 / Test | 两端数组 / Both arrays (SHA-256) | 比较回执 / Comparison (SHA-256) |
|---|---|---|
| `test_resume_from_checkpoint` | `37a59a369f08fd8f684485c03ad47d9c1c0cd259e697fa61d017d697f84a104b` | `fe5a4250bf70d8ae5a55cd0a867b0f93c4d62801801ad37989a742fdc511d78e` |
| `test_template` | `8f6d7e8642253ee6533c4bb984e86adf48b7305bc7c320ddc82f9ffe91b7ed94` | `030314e6b54709d5dc2682e5ffabb82ba2d0c105215937a3a4ea16db0f7d5174` |

### test_template · 首次梯度累积 / First gradient accumulation

`278256.0` 与 `278258.0` 在 cscg-qh04 同一张 RTX 4090（卡 2）上使用 Transformers 4.56.2、PEFT 0.17.1 和 Accelerate 1.10.1。两端在首次裁剪和更新前停止。4 个微批次的 8 条样本顺序、输入、掩码、标签、损失分母 233 及 336 个初始参数张量一致。两端的 168 个 LoRA A 梯度均为零，168 个 B 梯度均有差异。累积梯度范数分别为 7.94437828 和 7.92688957。保留原 dropout 0.05，未验证随机掩码相同。训练 L2 仍待核验。

Steps `278256.0` and `278258.0` used the same RTX 4090 (GPU 2, cscg-qh04), Transformers 4.56.2, PEFT 0.17.1 and Accelerate 1.10.1. Both stopped before clipping and the first update. The eight examples across four microbatches matched in order, inputs, masks and labels. The loss denominator was 233 on both sides and all 336 initial tensors matched. The 168 LoRA A gradients were zero on both sides. All 168 B gradients differed. Accumulated gradient norms were 7.94437828 and 7.92688957 respectively. Dropout remained at 0.05 and mask equality was not established. Training L2 remains open.

### cuDNN 检查消耗的随机数 / Random draws in the cuDNN support check

278955.0 在 cscg-qh04 单张 RTX 4090 上复现旧候选首微批损失与反向后的随机状态。首层 V 投影 dropout 后，CUDA 随机计数为 12。首次 cuDNN 支持检查创建两个形状为 `[1,2,16,64]` 的正态随机张量，使输出投影 dropout 前的计数变为 2,060。[168bd96c0](https://github.com/King-Wood-Shen/jittor/commit/168bd96c0b2c3b6cf8bc585410e1764a2d516900) 将检查用的输入改为同形状零张量。

279026.0 在 cscg-qh04 单张 RTX 4090 上用时 18 分 40 秒，22 项 CUDA 回归通过，回退为零。复用原生 278256.0。四个微批次的输入、初值和分母一致。以原生梯度二范数为分母，累积梯度相对误差下降，但零值位置不一致数增加。168 个梯度张量仍有差异，未通过训练 L2。

Step 278955.0 reproduced the previous candidate’s first microbatch loss and post-backward RNG state on one RTX 4090 at cscg-qh04. After the first V projection dropout the CUDA offset was 12. The first cuDNN support check drew two normal tensors of shape `[1,2,16,64]`, advancing the offset to 2,060 before the output projection dropout. The fix uses zeros of the same shape for that check.

Step 279026.0 took 18 min 40 s on one RTX 4090 at cscg-qh04. All 22 CUDA regression checks passed with zero fallbacks. Inputs, initialization and loss denominator matched the four native microbatches from 278256.0. Relative accumulated gradient error, normalized by the native Euclidean norm, decreased while zero-mask mismatches increased. Differences remain in 168 gradient tensors. Training L2 remains open.

| Step | 各微批结束的 CUDA 计数 / CUDA offsets after each microbatch | 相对误差 / Relative error | 零值位置差异 / Zero-mask mismatches |
|---|---|---:|---:|
| 278256.0 | 672, 1344, 2016, 2688 | 基准 / Reference | 0 |
| 278258.0 | 2720, 3392, 4064, 4736 | 0.240572 | 933 |
| 279026.0 | 672, 1344, 2016, 2688 | 0.029515 | 980 |

轨迹与比较摘要 / Timeline and comparison SHA-256

- `8113ae728d7b9701a78df4f410eedaf610584450e3c33ef59d3b42e79a2d0993`
- `3faa9a53eb5a0688433448e3913740b6633f3d033ec318730f49b6f07f5b9eb1`

## 模板首轮归约对照

281320.0 与 281322.0 在 cscg-qh04 各用一张 RTX 4090，分别运行 21 和 1099 秒。两端使用显式 cuBLAS 和 BF16 完整归约，原生选择 cuDNN 注意力，72 个带偏置线性层前向禁用 split-K。候选 eb4c0ff26 关闭可选 FlashAttention 扩展。原测试在首次裁剪与优化器更新前停止采集，未重复原例验收。

336 个可训练张量初值及四个微批次输入相同，分母均为 233，CUDA 随机计数均从 0 逐批增加 672 至 2688。微批次返回损失的最大绝对差为 1.20e-7 以内。梯度范数分别为 7.850386 和 7.858080，相对二范数误差 1.184%，最大绝对差 0.00537109375。绝对和相对容差均为 0.01 时无超差值，132 个张量中仍有 905 处零值位置不同，其中 434 处仅原生为零。候选零回退。训练 L2 未通过。

## Template gradient accumulation under controlled reduction

Steps 281320.0 and 281322.0 each used one RTX 4090 on cscg-qh04 for 21 and 1,099 seconds. Both used explicit cuBLAS and full BF16 reduction. Native PyTorch selected cuDNN attention and disabled split-K for 72 biased linear forwards. Candidate eb4c0ff26 disabled the optional FlashAttention extension. Capture stopped before the first clipping and optimizer update. The original test pass was reused.

All 336 initial trainable tensors and four input microbatches matched. Both denominators were 233 and CUDA RNG offsets advanced by 672 per microbatch from 0 to 2,688. Returned training losses differed by at most 1.20e-7. Gradient norms were 7.850386 and 7.858080. Relative L2 error was 1.184% with a maximum absolute difference of 0.00537109375. No gradient exceeded the 0.01 absolute and relative tolerances. Zero masks differed at 905 positions in 132 tensors, including 434 zeros unique to the native side. The candidate had zero fallback. Training L2 remains open.

SHA-256 (281322.0) `a8417b98116056d2341acf53c6681c1217e1770fa4b87fc028380808bc29f470`

## 模板训练的冻结输出层回放

在 cscg-qh04 上，各步骤均使用一张 RTX 4090。原生 283075.0 保存了首个微批次的输出层边界。283160.0 从形状为 `[2, 63, 896]` 的输入切取末 42 个位置，保留步幅 `[56448, 896, 1]` 时输入梯度与原生记录逐位一致。把切片压紧后有 2764 处不同，最大绝对差为 1.90735e-6。283165.0 的候选复现了该差异，分批矩阵乘法的梯度与原生一致。该步骤最后尝试在经典 cuBLAS 下禁用 split-K，因后端不支持而退出。

[Jittor 4f3f40103](https://github.com/King-Wood-Shen/jittor/commit/4f3f401036d0ee0ee274f33ec8984df4013a7c08) 在冻结权重的 BF16 无偏置线性层中保留这类切片的批次边界。283220.0 用时 474 秒，定向回归通过，回放的前向结果和输入梯度均逐位一致，后端回退为零。四个微批次的累计梯度仍需复核，训练 L2 保持未通过。

## Frozen output layer replay for template training

Each step used one RTX 4090 on cscg-qh04. Step 283075.0 captured the native output layer on the first microbatch. In 283160.0, the last 42 positions of a `[2, 63, 896]` input retained strides `[56448, 896, 1]` and reproduced the recorded input gradient exactly. Packing that slice changed 2,764 values by at most 1.90735e-6. The candidate reproduced the difference in 283165.0. Batched multiplication matched the native gradient exactly. The final probe in that step exited because classic cuBLAS could not enforce the requested split-K restriction.

[Jittor 4f3f40103](https://github.com/King-Wood-Shen/jittor/commit/4f3f401036d0ee0ee274f33ec8984df4013a7c08) preserves the batch dimension for these slices in biasless BF16 linear layers with frozen weights. Step 283220.0 took 474 seconds and passed the targeted regression. The replay matched both the forward result and input gradient bit for bit with zero backend fallbacks. Accumulated gradients across four microbatches still require verification. Training L2 remains open.

SHA-256 (283220.0) `4fec14a7bde310938e9515649742cc61b5b19cbb4e488c63f2f14acdfc572c31`

## 首个微批次的 LoRA B 梯度

原生 282953.0 和 Jittor 283316.0 各用一张 RTX 4090。候选使用 4f3f40103，在 cscg-qh04 上运行 1004 秒。336 份初始参数与输入摘要一致。第 23 层 up_proj 和 q_proj 的 LoRA B 输入、输出梯度和权重梯度共六份张量逐位一致，后端回退为零。首个微批次损失分别为 0.7846783996 和 0.7846784592。此处未验证四个微批次的累计梯度。

## LoRA B gradients on the first microbatch

Native step 282953.0 and Jittor step 283316.0 each used one RTX 4090. The candidate ran commit 4f3f40103 on cscg-qh04 for 1,004 seconds. The inputs and all 336 initial parameter digests matched. For the LoRA B modules of layer 23 up_proj and q_proj, the inputs, output gradients and weight gradients matched bit for bit across all six tensors with zero backend fallbacks. The first microbatch losses were 0.7846783996 and 0.7846784592 respectively. This check did not cover accumulation across four microbatches.

SHA-256 (283316.0) `13a7d1ce6bdcc03f19de29c076d1242bda8202a5c683be7075b048f294c973dc`

## test_resume_from_checkpoint · 2026-12-23 · 恢复后的首个微批 / First microbatch after resume

从第 5 步恢复后，两端的 336 个可训练张量和首个微批输入逐值一致。原生 292294.0 使用 cuDNN 注意力。候选 292458.0 将 CUDA 随机状态从种子 42、偏移 2027522048 恢复到原生快照的种子 42、偏移 17568。24 层中每层的 Q、K、V、输出投影、MLP 和整层输出共 144 处，形状和数值哈希全部相同。候选在第 23 层输出处停止，后端回退为零。此对照未验证默认恢复路径、反向传播或参数更新。训练 L2 仍待验证。

After resuming at step 5, both runs matched on all 336 trainable tensors and the first microbatch inputs. Native step 292294.0 used cuDNN attention. Candidate step 292458.0 restored the native checkpoint’s CUDA offset of 17,568 in place of 2,027,522,048, with seed 42 unchanged. Shapes and value hashes matched at all 144 observations across 24 layers, covering Q, K, V, output projection, MLP and block outputs. The candidate stopped at block 23 with zero backend fallbacks. The default resume path, backward pass and optimizer update remain unverified by this comparison. Training L2 remains open.

| Step | Host · RTX 4090 | Time | report.json SHA-256 |
|---|---|---|---|
| 292294.0 | cscg-qh04 · 4 | 00:00:29 | `af3685d9f82569ff8b4ddf1a999bba11f96a2e101a44494629e87f13e1e95076` |
| 292458.0 | cscg-qh04 · 5 | 00:11:53 | `6d8d64ca3cceee945962142129ae6e3e28870b366e59fe6af8329d409d7fc4e0` |
