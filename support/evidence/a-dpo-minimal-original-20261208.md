# A 组 DPO 原例 / A-group DPO original

固定上游 / Fixed upstream: [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。精确节点 / Exact node: [`tests/train/test_rlhf.py::test_dpo_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlhf.py#L60)。

## 中文

使用原例 Qwen2-0.5B、`AI-ModelScope/orpo-dpo-mix-40k#20`、LoRA、batch 1、梯度累积 1、两步训练和 checkpoint 推理配置。独立原生 PyTorch 与 Jittor 各在单张 NVIDIA RTX 4090 上完成未修改断言的官方 pytest，JUnit 每侧均为 1 通过、0 失败、0 错误、0 跳过。

Jittor 设备轨迹记录了两次训练步骤：626 个参数张量和 336 个梯度张量均位于 `cuda:0`，loss 也位于该设备。候选采用后端回退为 error 的配置，并验证真实 tensorboardX SummaryWriter 写出非空 event 文件。最终 checkpoint 的 global_step=max_steps=2；336 个 adapter 张量共 4,399,104 个元素均有限，168 个 LoRA-B 张量均有非零值。adapter、optimizer、scheduler、RNG、trainer state 文件已保存，原例 checkpoint 推理产生 1 条结果。

仅授予此精确节点的 L1 功能通过，以及原例训练、保存、checkpoint 推理范围的 L3。独立匹配初始权重、batch、梯度和更新的 L2 对照仍未完成；不同依赖版本或独立随机初始化的轨迹不合并作为数值通过。原例没有恢复训练或性能断言，不外推恢复能力；同步性能未测，不声明 L4 通过。作业耗时不作为性能验收。旧失败和环境问题原件保留；原始日志、JUnit、设备与资产身份、checkpoint 哈希在仓外保存。完整 A 组清单仍未完成。

## English

The unchanged original uses Qwen2-0.5B, `AI-ModelScope/orpo-dpo-mix-40k#20`, LoRA, batch size 1, accumulation 1, two training steps and checkpoint inference. Independent native PyTorch and Jittor each passed the official pytest on one NVIDIA RTX 4090: one pass and zero failures, errors or skips per backend.

Both observed Jittor training steps placed all 626 parameter tensors, 336 gradient tensors and the loss on `cuda:0`. Backend fallback was configured as error, and a real tensorboardX SummaryWriter produced a nonempty event file. The final checkpoint has global_step=max_steps=2. All 336 adapter tensors, containing 4,399,104 elements, are finite; all 168 LoRA-B tensors contain nonzero values. Adapter, optimizer, scheduler, RNG and trainer-state files are saved. Original checkpoint inference produced one result row.

This grants only bounded L1 and original training/save/checkpoint-inference L3 coverage. Matched-initial-state L2 comparisons of outputs, gradients and updates remain open; trajectories from different dependency versions or independent initializations are not numerical acceptance. The original has no resumed-training or performance assertion; no resume coverage or L4 pass is claimed. Synchronized performance was not measured, and job runtime is not a performance verdict. Historical failures and environment issues remain retained. Raw logs, JUnit, placement/asset identity and checkpoint hashes are stored outside the repository. The full A-group inventory remains incomplete.

<a id="dpo-frozen"></a>

## 第 2 步适配器交叉核验 / Step-2 adapter cross-check

原例 239459.0 和 246916.0 保存了相同的用户输入。固定 Qwen2-0.5B、43 个 ChatML 输入词元和 SDPA，分别加载两份第 2 步适配器。278360.0 在 cscg-qh04 单张 RTX 4090（卡 1）上完成原生端采集，随后候选端超时。278390.0 在同节点另一张 RTX 4090（卡 2）上复用已核验的原生数组，仅补候选端，用时 19 分 12 秒。原生与候选分别使用 Transformers 4.48.3 和 4.56.2，候选 Jittor 为 `db262668e`，回退计数为零。

固定任一适配器，两个后端的 151,936 个末位 logits 均逐字节一致。更换适配器时有 150,035 个值改变，最大绝对差为 3.046875。四次首选词元均为 1249。此处仅比较一次前向，未核验完整采样、训练初值、梯度和更新，保留 L1/L3。

Original steps 239459.0 and 246916.0 recorded the same user input. Each step-2 adapter was tested with Qwen2-0.5B, a fixed 43-token ChatML prompt and SDPA. Step 278360.0 captured both native arrays on one RTX 4090 (GPU 1, cscg-qh04) before timing out during candidate execution. Step 278390.0 reused the verified arrays and completed only the candidate checks on another RTX 4090 (GPU 2, same node) in 19 min 12 s. Native and candidate used Transformers 4.48.3 and 4.56.2 respectively. Jittor `db262668e` reported zero fallbacks.

For either fixed adapter, all 151,936 last-position logits matched byte for byte across backends. Switching adapters changed 150,035 values with a maximum absolute difference of 3.046875. Token 1249 ranked first in all four runs. This single forward pass did not test full sampling, training initialization, gradients or updates. L1/L3 remain unchanged.

| 适配器来源 / Adapter source | FP32 logits SHA-256 |
|---|---|
| 239459.0 | `b44f167695d9f8eefc23bb455a2eed3869bc986dfd6f83062edc437fb84053d7` |
| 246916.0 | `c9a39c237b0225cd3678acd3688b5ddba03f4f04d884a6448a114978bdcf4fdc` |

## 两步受控回放 / Controlled two-step replay

原生 278559.0 在 cscg-qh10 卡 5 运行 1 分 28 秒，候选 278562.0 在 cscg-qh09 卡 4 运行 21 分 17 秒，各为一张 RTX 4090。使用固定上游的训练参数、Transformers 4.56.2 和 PEFT 0.17.1。原生观察器复现 239459.0 两步的损失、梯度范数、偏好对数概率及奖励差，最终 336 个适配器张量逐值一致。Jittor `db262668e` 零回退。实测 dropout 已禁用。

两批输入、标签、掩码在替换前已匹配。回放固定这些数组、有效标签计数 1165 和 610 以及全部 4,399,104 个可训练初值，后续各自更新。首步 LoRA A 梯度均为零，168 个 LoRA B 梯度张量均有差异。下表相对误差按差值的二范数除以原生二范数计算，更新指相邻参数之差。跨节点诊断未重跑推理、未核验完整优化器状态，保留原 L1/L3，训练 L2 未通过。

Native step 278559.0 used GPU 5 on cscg-qh10 for 1 min 28 s. Candidate step 278562.0 used GPU 4 on cscg-qh09 for 21 min 17 s. Each used one RTX 4090 with the pinned training arguments, Transformers 4.56.2 and PEFT 0.17.1. The native observer reproduced both steps of 239459.0 for loss, gradient norm, preference log probabilities and reward margin. All 336 final adapter tensors matched. Jittor `db262668e` reported zero fallbacks. Dropout was disabled.

Both batches already matched on input IDs, labels and masks before replacement. The replay fixed these arrays, label counts of 1165 and 610, and all 4,399,104 trainable initial values. Each side then updated independently. All first-step LoRA A gradients were zero and all 168 LoRA B gradient tensors differed. Relative errors divide the norm of the difference by the native norm. Updates are differences between consecutive parameter snapshots. This cross-node diagnostic omitted inference and full optimizer state verification. L1/L3 stand and training L2 remains open.

| 步 / Step | 原生损失 / Native loss | 候选损失 / Candidate loss | 原生梯度范数 / Native norm | 候选梯度范数 / Candidate norm | 梯度相对误差 / Gradient error | 更新相对误差 / Update error |
|---|---|---|---|---|---|---|
| 1 | 0.69314718 | 0.69315022 | 88.30466461 | 87.70753479 | 0.063241 | 0.266735 |
| 2 | 0.62198955 | 0.57904541 | 85.87559509 | 81.08559418 | 0.084242 | 0.344086 |

比较摘要 / Comparison SHA-256 `e5f589269cb987a434a9bb5048bbba94b3d563766002e7f3181dc8a683353e34`

## 显式融合 AdamW 衰减 / Explicit fused AdamW decay

278606.0 在 cscg-qh06 卡 3 单张 RTX 4090 上复现首步 LoRA A 零梯度更新。原生显式融合路径直接减去衰减量，默认路径先舍入乘数。旧候选在两种设置下均使用后者。1,966,080 个 FP32 值中，显式融合与原生有 333,433 处不同，最大绝对差约 3.73 × 10⁻⁹。

[修复 c39ec72c1](https://github.com/King-Wood-Shen/jittor/commit/c39ec72c13a5531d2658f7667430bcdc80761a2d) 仅调整显式融合的 CUDA FP32 衰减。278682.0 在 cscg-qh04 卡 6 单张 RTX 4090 上耗时 8 分 11 秒。5 元素复现和全量归档对照中，显式融合和默认路径分别与原生逐值一致。3 项回归通过，零回退。仅验证该更新分量，不改变训练 L2 判定。

Step 278606.0 reproduced the first zero-gradient LoRA A update on one RTX 4090 (GPU 3, cscg-qh06). Native explicit fusion subtracts the decay directly. The default path first rounds the multiplier. The old candidate used the latter in both modes. Explicit fusion differed on 333,433 of 1,966,080 FP32 values, with a maximum absolute difference of about 3.73 × 10⁻⁹.

The linked fix changes only explicit fused CUDA FP32 decay. Step 278682.0 took 8 min 11 s on one RTX 4090 (GPU 6, cscg-qh04). Both explicit fusion and default mode matched their respective native results exactly on the five-element case and the full archived array. Three regressions passed with zero fallbacks. This covers one component of the update and leaves training L2 open.

| FP32 | SHA-256 |
|---|---|
| fused=True | `63ed0613a8e53dd0209ab04e11718cd697c8bb0a4db421cd03596a7d83cb69e4` |
| fused=None | `74db77dd438737e42df0fbfeec982241924816b5378d3d2947b8c9c6dc53b55d` |

## 首层带偏置投影对照 / First-layer projections with bias

278600.0 在 cscg-qh04 上记录参考模型首层。两个后端归一化输出相同。候选加观察器后，第二个分数未复现先前记录，因此以下结论限于固定张量。278671.0 在 cscg-qh06 上保存前五组原生结果，后续独立偏置实验因需要 cuBLASLt 中止。278738.0 在 cscg-qh04 上复用这五组并补齐带偏置投影。每步各用一张 RTX 4090。

默认设置下，两端分别复现自身 Q、K、V。跨端 K、V 一致，Q 有 432,516 / 1,591,296 个值不同。两端同时将 `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction` 设为 `False`，带偏置 Q、K、V 共 2,045,952 个值全部相同。此对照未验证默认训练 L2。

Step 278600.0 on cscg-qh04 recorded identical normalized inputs in the reference model. The candidate observer did not reproduce the earlier second score, which limits this finding to fixed tensors. Step 278671.0 on cscg-qh06 saved five native results before a separate bias experiment required cuBLASLt and stopped. Step 278738.0 on cscg-qh04 reused those five results and completed the projections with bias. Each step used one RTX 4090.

Both backends reproduced their own default Q, K and V. K and V matched across backends, while 432,516 of 1,591,296 Q values differed. With reduced-precision BF16 reduction disabled on both sides, all 2,045,952 projection values matched. Default training L2 remains open.

原生和候选结果的 SHA-256 / Native and candidate result SHA-256

- `4357528ef553208ba68a6491855e7167380687f073066df908e39a9e077797d5`
- `a040d77d9651c4c20d42ab3639b64ad855f38bd4fefc6fa7fe96ef534812f712`

## 两步受控回放 / Two-step controlled replay

278832.0 在 cscg-qh06 的单张 RTX 4090 上用时 24 分 51 秒。两端都关闭 BF16 低精度归约，候选采用 `c39ec72c1`，回退为零。复用 278559.0 的初值和批次。初始 336 个张量及两个批次的输入、标签和掩码逐值相同。原生端自身的第二步损失也随设置变化，因此本对照不能替代默认配置验证。

Step 278832.0 took 24 min 51 s on one RTX 4090 at cscg-qh06. Both backends disabled reduced-precision BF16 reduction. The candidate used `c39ec72c1` with zero fallbacks. Both reused the initialization and batches from 278559.0. All 336 initial tensors and both batches of inputs, labels and masks matched. This setting also changed the native second loss, limiting the comparison to this configuration.

| 步 / Step | 原生损失 / Native loss | 候选损失 / Candidate loss | 梯度相对误差 / Relative gradient error | 参数更新相对误差 / Relative update error |
|---|---:|---:|---:|---:|
| 1 | 0.69314718 | 0.69314718 | 0.046947 | 0.238589 |
| 2 | 0.66942865 | 0.69985282 | 0.064000 | 0.319011 |

相对误差为差向量的二范数除以原生向量的二范数。首步 168 个 LoRA B 梯度张量均有差异。末步参数有 4,368,850 / 4,399,104 个值不同。按优化器存储槽号和形状比较，一阶和二阶矩各 336 个张量均有差异。槽号与参数名称的映射未独立验证。训练 L2 未通过。

Relative error divides the Euclidean norm of the difference by the native norm. All 168 first-step LoRA B gradient tensors differed. Final parameters differed at 4,368,850 of 4,399,104 values. All 336 first moments and 336 second moments differed by saved slot index and shape. Slot-to-name mapping was not independently verified. Training L2 remains open.

比较摘要 / Comparison SHA-256 `b7c985e84a28fa1e779844cccb119091dab3e149929743d038910533a29b84d0`

## CUDA 注意力后端对照 / CUDA attention backends

281017.0 在 cscg-qh06 单张 RTX 4090 上用时 597 秒。复用 278600.0 的原生首层 Q、K、V 和布尔掩码。原生 PyTorch 选择 EFFICIENT_ATTENTION，1591296 个前向值全部复现。候选 [3bf2e26a1](https://github.com/King-Wood-Shen/jittor/commit/3bf2e26a18699167b98eac8971ea9876dcaf0451) 使用 cuDNN，12 个值不同但均在容差内，后端回退为零。上游梯度由种子 42 生成，取正负一。下表绝对与相对容差均为 0.01。

281017.0 used one RTX 4090 on cscg-qh06 for 597 seconds. It reused the native first-layer Q, K, V and Boolean mask from 278600.0. PyTorch selected EFFICIENT_ATTENTION and reproduced all 1,591,296 forward values. The cuDNN candidate at 3bf2e26a1 differed at 12 values, all within tolerance, with zero fallback. The upstream gradient used random signs with seed 42. Both absolute and relative tolerances were 0.01.

| 梯度 / Gradient | 最大绝对误差 / Max absolute error | 超差 / Outside | 零值差异 / Zero mismatches |
|---|---:|---:|---:|
| Q | 0.0372314453125 | 91 | 5 |
| K | 0.03125 | 0 | 0 |
| V | 0.0625 | 0 | 2 |

281031.0 在同一节点单卡用时 5 秒。仅在 PyTorch 内切换到 cuDNN 9.19，相对原生默认路径的前向和三个梯度的最大差、差异数、超差数和零值差异数均与上表对照相同。未验证差异索引逐一相同。以 CUDA FP64 数学路径舍入至 BF16 为参照，Q 梯度超差数分别为高效注意力 774、cuDNN 588、BF16 数学路径 0。

281034.0 在同一节点单卡用时 30 秒。原生只启用 cuDNN 注意力，复用 278832.0 的候选结果，两端均禁用 BF16 低精度归约。两批输入和初值一致。两步梯度相对误差为 4.58% 和 6.24%，第二步损失分别为 0.731653 和 0.699853。注意力后端选择无法解释全部差异，训练 L2 未通过。

281031.0 took five seconds on one GPU on the same host. Changing PyTorch alone to cuDNN 9.19 reproduced the peak errors and counts of changed, out-of-tolerance and zero-mask values versus its default path for the forward and all three gradients. This does not establish identical mismatch indices. Against CUDA FP64 math rounded to BF16, Q gradient violations numbered 774 for efficient attention, 588 for cuDNN and zero for BF16 math.

281034.0 took 30 seconds on one GPU on that host. It restricted native attention to cuDNN and reused the candidate from 278832.0. Reduced-precision BF16 reduction remained disabled on both sides. Both batches and the initial trainable parameters matched. Relative gradient errors were 4.58% and 6.24%. Second-step losses were 0.731653 and 0.699853. Backend selection alone did not resolve the training L2 discrepancy.

SHA-256 (281017.0 / 281031.0 / 281034.0)

- `fbd5129ced2753c0e972512e62d648bf44c0c66ce1cec6307df130f22ad51449`
- `0911e068777e2058dc0f43855854421994c1730abbd14832d31b7a242abb0863`
- `6c86a53253275bae2a532f083d8cab53bb5291a27dcfb2aad03857793ff0fd3c`

## CUDA 无偏置投影与回放 / Biasless CUDA projections and replay

以下各步在 cscg-qh04 各用一张 RTX 4090。281038.0 用留存的首层输入、掩码和重建的 0 到 887 位置进行分段检查。两端均用 cuDNN 注意力并关闭 BF16 低精度归约。旋转编码、注意力输出和两次归一化均相同。门控和上投影分别有 2692 和 2980 个值不同。首层输出有 10528 个不同，含 19 个零值差异。

281045.0 中原生 cuBLAS 拒绝禁止 split-K。281047.0 的两种原生 cuBLASLt 配置均消除门控和上投影差异，下投影仍有 2974 处差异。281049.0 按投影固定输入，候选下投影匹配原生 cuBLAS。281055.0 的探针在前端作用域外检查精度而中止。281067.0 在前端作用域内用经典 cuBLAS 分别对照三份原生输入，三个投影逐值相同。

[75f55355e](https://github.com/King-Wood-Shen/jittor/commit/75f55355e29cfaf6c12dbe6affed5bac83eabff1) 在完整归约的合格 BF16 无偏置线性层支持显式 cuBLAS。自动模式的选择器名称改为 default。281092.0 的首层 18 个检查点全部相同，梯度测试通过，后端切换测试失败。[eb4c0ff26](https://github.com/King-Wood-Shen/jittor/commit/eb4c0ff26559412b7cda10f5a35c0dab76495c10) 修正热调用与图复用选择，281202.0 通过原切换测试，并完成候选两步回放，含编译共 1327 秒。

与 281034.0 的相同初值、相同输入对照，首步梯度相对误差由 4.58% 降到 1.41%，第二步仍为 6.23%。两步最大绝对梯度差为 0.0703125、0.328125，零值位置差异为零。末步损失为 0.731653 对 0.704513。候选无后端回退，训练 L2 未通过。

Each step used one RTX 4090 on cscg-qh04. Step 281038.0 applied the saved first-layer input and mask with reconstructed positions 0 to 887. Both backends used cuDNN attention with reduced-precision BF16 reduction disabled. Rotary embeddings, attention output and both normalizations matched. The gate and up projections differed at 2,692 and 2,980 values. The block output differed at 10,528 values including 19 zero-mask differences.

In 281045.0 native cuBLAS rejected the no-split-K mode. Both native cuBLASLt modes in 281047.0 matched gate and up projections, leaving 2,974 down-projection differences. Step 281049.0 matched the candidate down projection to native cuBLAS on identical input. Step 281055.0 checked precision outside the frontend scope and stopped. Step 281067.0 compared classic cuBLAS on the three fixed native inputs inside the scope and matched all three projections.

Commit 75f55355e supports explicit cuBLAS on eligible full-reduction BF16 biasless Linear calls. The automatic selector now reports default. Step 281092.0 matched all 18 first-layer checks and passed the gradient test but failed the backend switch test. Commit eb4c0ff26 corrected warm dispatch and graph reuse. Step 281202.0 passed the unchanged switch test and completed the two-step candidate replay in 1,327 seconds including compilation.

Compared with 281034.0 on the same initial trainable values and inputs, relative gradient error dropped from 4.58% to 1.41% on step one and remained 6.23% on step two. Peak gradient errors were 0.0703125 and 0.328125 with no zero-mask differences. Final losses were 0.731653 versus 0.704513. The candidate had zero fallback. Training L2 remains open.

SHA-256 (281038.0 / 281047.0 / 281049.0 / 281067.0 / 281092.0 / 281202.0)

- `bbe960f500d8365c78e0e1a8695023109ad3904d6150051008d91cb38d517e21`
- `419440c6ba81805237bccef7b6adf71eed122125bc678f4842223dc3b90c21a7`
- `32989007ea1058a79903f812c5624dffcae29f8b1b7cc50551e0638d6b396f5d`
- `3aa575a719a873e31498b60311353061e0c2e64cd949a9647460451af1654dd6`
- `ebd2c4f7da08feb0a4048b659ee7f2228f08b290f22e7d5a6cc932bda32821af`
- `5e01e634445f5f589098c0fb4a351467b1588ea055cf0940f6ef4c86703e9bca`

## 带偏置投影的两步对照

281290.0 在 cscg-qh06 单张 RTX 4090 上运行 34 秒。PyTorch 使用 cuDNN 注意力、显式 cuBLAS 和 BF16 完整归约，只在 72 个带偏置线性层前向禁用 split-K。复用 281202.0 的候选记录，336 个可训练张量初值和两个批次匹配。两步梯度相对误差分别为 1.44% 和 6.06%，最大绝对差为 0.0859375 和 0.2265625。梯度零值位置一致，第二次参数更新量有一处零值位置不同。末步损失为 0.696090 与 0.704513。训练 L2 未通过。

## Two-step comparison of biased projections

Step 281290.0 ran for 34 seconds on one RTX 4090 on cscg-qh06. PyTorch used cuDNN attention, explicit cuBLAS and BF16 full reduction, disabling split-K only for the forward calls of 72 biased linear layers. All 336 initial trainable tensors and both batches matched the saved candidate from 281202.0. Relative gradient errors were 1.44% and 6.06% with maximum absolute differences of 0.0859375 and 0.2265625. Gradient zero masks matched. The second parameter update had one zero-mask difference. Final losses were 0.696090 and 0.704513. Training L2 remains open.

SHA-256 (281290.0) `61aebd970f6036d5c13f726b061ae2b22af2739af884c87d0472f9dd6354b69f`

## 显式数学注意力两步对照 / Two-step math SDPA replay

在 cscg-qh04 上，281571.0（原生，21 秒）和 281575.0（候选，1428 秒，含编译和回归）各使用一张 RTX 4090。延续 281290.0 的原生带偏置投影设置，两端显式选择数学注意力。候选使用 [1d3d1b297](https://github.com/King-Wood-Shen/jittor/commit/1d3d1b297cbbeb5f28ac9ae0fd69eec34eb3de3d)。首层注意力的前向和 V 梯度逐位相同，Q、K 梯度最大绝对差分别为 0.00024414、0.00048828，未超差。

两端 336 个可训练张量初值和两批输入完全相同，候选零回退。两步梯度相对 L2 误差分别为 1.35% 和 5.10%。按绝对和相对容差各 0.01 统计，分别有 687 和 22680 个梯度值超差，首步全部来自 LoRA B。梯度零值位置相同，两次参数更新和末步优化器两组矩均在容差内。末步损失为 0.690377 和 0.679572。此受控回放仍未通过训练 L2。

Steps 281571.0 (native, 21 s) and 281575.0 (candidate, 1428 s including build and regression checks) each used one RTX 4090 on cscg-qh04. Both selected math SDPA and the native run retained the biased projection settings from 281290.0. With candidate 1d3d1b297, first-layer attention outputs and V gradients matched bitwise. Q and K gradient errors peaked at 0.00024414 and 0.00048828, within tolerance.

All 336 initial trainable tensors and both input batches matched exactly. The candidate recorded zero fallback. Relative gradient L2 errors were 1.35% and 5.10%. With absolute and relative tolerances of 0.01 each, 687 and 22,680 gradient values exceeded tolerance, all in LoRA B on the first step. Gradient zero masks matched. Both parameter updates and both final optimizer moments stayed within tolerance. Final losses were 0.690377 and 0.679572. Training L2 remains open.

SHA-256

- 281571.0 receipt `af9aa3ac303e0e9f4a948c3c9ed7866b7f1d8f4e83cf5d523ae4c8a7357f7f95`

- 281575.0 receipt `d969bf296d4aa9538c0ffa932e307f8b9ac3a70efc8560598ee1f3af52989e59`

- SDPA `aff09706ea5e78cfb22e61641daa2be511840334ea2bf326eda439425ad0b825`

- Comparison `2fc57b4ee3df0d64388b38ec3e7c2c2e1c73a92d5254e2eb6a33ca1de17d32da`

## 首批对数概率与反向偏差 / First-batch log probabilities and backward divergence

284336.0 在 cscg-qh04 使用一张 RTX 4090，耗时 1,288 秒（含编译），回退次数为零。[候选 e3d7cb17f](https://github.com/King-Wood-Shen/jittor/commit/e3d7cb17fbe4dbb2819f696c68b99d559b110829) 启用了逐行 logsumexp 和短行求和，沿用数学注意力、显式 cuBLAS 和 BF16 全精度归约。与原生 281571.0 比较，两批输入及 336 个可训练张量的初值逐位一致。首批选中和拒绝序列的对数概率分别为 −657.356262 和 −879.656372，均与原生完全相同。对照 283364.0 的 50 处记录，25 处前向、末归一化输出梯度和第 23 层输出梯度逐位一致。逆序检查时，首处差异出现在第 22 层输出梯度（从 0 编号）。

两步梯度相对 L2 误差为 0.88% 和 7.47%。绝对和相对容差均为 0.01 时，分别有 255 和 52,674 个值超差。相较 281575.0，首步超差减少，第二步增加。两次更新和末步 672 个优化器矩张量均在数值容差内，第二次更新有一处零值位置不一致。末步损失为 0.690377（原生）和 0.634537（候选）。该受控回放未通过训练 L2。

Step 284336.0 used one RTX 4090 on cscg-qh04 for 1,288 seconds including compilation, with zero fallbacks. Candidate e3d7cb17f enabled row-wise logsumexp and short-row sums with math SDPA, explicit cuBLAS and full-precision BF16 reductions. Both batches and the initial values of all 336 trainable tensors matched native step 281571.0 bitwise. First-batch chosen and rejected log probabilities matched exactly (−657.356262 and −879.656372, rounded for display). Of the 50 boundaries recorded by 283364.0, all 25 forward tensors and the output gradients of the final normalization and layer 23 matched bitwise. The first mismatch in backward order was the output gradient of layer 22 (zero-based).

Relative gradient L2 errors were 0.88% and 7.47%. At absolute and relative tolerances of 0.01 each, 255 and 52,674 values exceeded tolerance. Compared with 281575.0, the first count fell and the second rose. Both updates and all 672 final optimizer moment tensors stayed within numerical tolerance. The second update had one zero-mask mismatch. Final losses were 0.690377 (native) and 0.634537 (candidate). Training L2 remains open.

Jittor 2.0.2 · Transformers 4.56.2 · PEFT 0.17.1 · TRL 0.26.2

SHA-256

- 284336.0 receipt `6ecad681728ce19849e1c11055f9739666723bee211164aafbf773a69cd26b2d`

- Boundary comparison `0ca35aeed18558c8b7dc52ae4615c46a744278db7e45085642b1e052c236649e`

- Two-step comparison `c5b3249d9e95873686a1eeba6b4a569c46712c00d8882e7da9286dad626455cd`

### 2026-12-21 · DPO 末层权重梯度 / Last-block weight gradients

固定第一个批次的输入、掩码、初始适配器和末层输出梯度，对照原生 284540.0。在单张 RTX 4090 上，候选 284801.0 的第 23 层七组 LoRA B 权重梯度共 98 个值不同。采用显式 cuBLAS 计算权重梯度后，285058.0 的四项 CUDA 回归测试通过，七组梯度全部逐值相同，后端回退次数为零。16 处对照仍有三处不同，分别为 K 和 V 投影的 LoRA B 输出梯度，以及上一层输出梯度。最后的断言失败，退出码为 1，耗时 14 分 32 秒。训练 L2 仍待验证。

With the first batch inputs, mask, initial adapters and last-block output gradient fixed, candidate 284801.0 differed from native 284540.0 at 98 entries across seven LoRA B weight gradients in layer 23. On one RTX 4090, step 285058.0 passed four CUDA regression tests and matched all seven gradients elementwise using explicit cuBLAS for weight gradients. There were zero backend fallbacks. Three of 16 comparisons still differed, covering the LoRA B output gradients for K and V and the preceding block’s output gradient. The final assertion failed with exit code 1 after 14 min 32 s. Training L2 remains open.

- Jittor [9953e211e](https://github.com/King-Wood-Shen/jittor/commit/9953e211eaecd49e5cacc6bfadb190ee60fc51ab)
- 284801.0 report SHA-256 `f97a0c6544cd5e4d3265041154417e4494c5d9b9960fc90484006029958b9b2e`
- 285058.0 report SHA-256 `373d335772e2fb39022301496f3d52f9de1b88a2d486e816d23f039468ba84c8`
- 285058.0 CUDA regression SHA-256 `39c9b023895c556d13ce3499631c242d4d1e925d9ddc872745ec61c0fd2de727`

### 2026-12-21 · DPO 重复头梯度 / DPO repeated-head gradients

在单张 RTX 4090 上，285996.0 与原生 285838.0 的键、值梯度分别差 2 和 4 个值。286141.0 的数值已对齐，但展开视图的步长测试失败。286314.0 通过四项视图回归，但混合精度模式在每次加法后舍入。286486.0 限制累加期间的精度转换，保留原始广播视图，启用 `JITTOR_TORCH_ORDERED_HEAD_GRAD=1`，用四路 FP32 累加后转回 BF16。在 cscg-qh10 上耗时 00:12:21，新增的混合精度回归通过，后端回退为零。固定首批输入及末层上游梯度时，12 份注意力张量、16 处末层观测和 7 组 LoRA B 权重梯度均与原生逐位一致。两步训练对照仍待验证。

On one RTX 4090, step 285996.0 differed from native 285838.0 at two key gradient entries and four value gradient entries. Step 286141.0 matched the values but failed the expanded view stride test. Step 286314.0 passed four view regressions but rounded each addition under autocast. Step 286486.0 restricted precision conversion during accumulation, retained the native broadcast view and used four FP32 accumulators before casting to BF16 with `JITTOR_TORCH_ORDERED_HEAD_GRAD=1`. It ran for 00:12:21 on cscg-qh10 and passed the new autocast regression with zero backend fallbacks. With first-batch inputs and the last-block upstream gradient fixed, all 12 attention tensors, 16 last-block observations and seven LoRA B weight gradients matched the native references bit for bit. Two-step training validation remains open.

- Jittor [2d0a361af](https://github.com/King-Wood-Shen/jittor/commit/2d0a361af6c2072bcbc721d064d74a6b4ff98acc)
- 286486.0 report.json SHA-256 `5424ed0692435714779301a4c8bcc6339bdb2e098f9fe4a9511e1ec7a744c1b8`
- 286486.0 regression.log SHA-256 `f746c9254f524f10cb4599b8e91797bdbed2dded82bd9edc31a3c91832d22d84`
- 286486.0 candidate.log SHA-256 `7d2aae3136a014eae204017ccf9233557858aa342f9923f228cf1d62461038d2`

### 2026-12-21 · DPO 两步受控回放 / Two-step controlled DPO replay

使用 Qwen2-0.5B、固定的两批输入和 LoRA 初值，双方均使用数学注意力并关闭 BF16 低精度归约。候选 286553.0 使用上文的 Jittor 2d0a361af，在 cscg-qh04 的 7 号 RTX 4090 上运行 21 分 39 秒，后端回退为零。首批 50 处前反向观测与 283364.0 完全一致。对照原生 281571.0，每步 336 个梯度张量的 4,399,104 个值均逐位相同。两步损失、梯度范数、选中和拒绝样本的对数概率及奖励差值完全相同。两次更新及优化器的 672 个矩张量均无超差或零位置不一致，第二次更新后参数最大绝对差为 3.73e-9。此次固定了注意力后端和归约精度，官方训练 L2 仍待验证。

Both runs used Qwen2-0.5B, identical batches and initial LoRA parameters, math attention and full-precision BF16 reductions. Candidate 286553.0 used Jittor 2d0a361af above on one RTX 4090 (cscg-qh04, GPU 7) for 21 min 39 s with zero backend fallbacks. All 50 first-batch forward and backward observations matched 283364.0. Against native 281571.0, all 4,399,104 values across 336 gradient tensors matched bit for bit at each step. Both losses, gradient norms, chosen and rejected log probabilities and reward margins matched exactly. Neither update nor any of the 672 optimizer moment tensors exceeded tolerance or differed in zero locations. The maximum absolute parameter difference after step two was 3.73e-9. This replay fixed the attention backend and reduction precision. Official training L2 remains open.

- 286553.0 math980.json SHA-256 `74b0450f50466a7123daa43e16b048bc62b5210d056005547f60cbc648993b7f`
- 286553.0 compare967.json SHA-256 `c186b844c13173d4c02dcc849a322ff4792f3d7319579be18ec53bf9e4772dea`
- 286553.0 jittor/receipt.json SHA-256 `9a687e36165f6ca8e513875a887ebff4c50bb3eb171ae02fc5b6fb032004b57f`
- 286553.0 jittor/optimizer.json SHA-256 `dd422ee81f745d6c36221a326de158a1d5f69a6b03aee4f7ac5338752c94a205`

## DPO 固定前缀推理 / Fixed-prefix DPO inference

287260.0（Jittor `d5c26ab51`，cscg-qh04，单张 RTX 4090，592 秒）使用同一组 336 份候选 LoRA 参数，固定原生回复的前 180 个预测位置。诊断脚本将 48 个 K/V 投影的偏置分开相加，并把两组 K/V 头分别展开给七个查询头。24 层均使用无显式掩码的因果数学注意力。与 287037.0 的原生记录相比，264 处张量完全相同。与 287028.0 的原生输出相比，180 × 151,936 个分数均相同，无后端回退。此结果只覆盖固定前缀，完整生成和官方训练仍待验收。

Step 287260.0 (Jittor `d5c26ab51`, cscg-qh04, one RTX 4090, 592 seconds) used the same 336 candidate LoRA tensors and teacher forcing for the first 180 predictions of the native reply. The probe added bias separately for 48 K/V projections and expanded each of the two KV heads to seven query heads. All 24 layers used causal math attention without an explicit mask. All 264 observations matched the native trace from 287037.0. All 180 × 151,936 scores matched native step 287028.0 with no backend fallback. Full generation and official training remain open.

- 287037.0 native.json SHA-256 `1697ed5c091c2b7ee888d1fa5ec5c20b9c7c40c762ef5faa7aad87f17bb879f7`
- 287260.0 jittor.json SHA-256 `5a9da977c2ba1a653506d179e0676697e277d76535043424556c257bb0faddef`
- 287260.0 jittor.log SHA-256 `4ba255b8e6f9d528127a6d16d0eb96b2f28ff72564ab9237fb6225cabe6d6f23`

## 分组查询注意力接口 / Grouped-query attention

287294.0 在 cscg-qh04 单张 RTX 4090 上用时 623 秒。Jittor [4be74ff37](https://github.com/King-Wood-Shen/jittor/commit/4be74ff3705830476ce5d45d53b62574e7612482) 在显式数学后端启用 `JITTOR_TORCH_GQA_MATH=1`，由框架处理无掩码 BF16 推理的分组头。因果与非因果两项 CUDA 回归通过。复用上述固定前缀和 336 份适配器参数，264 处观测及 180 个位置的全部分数均逐值一致，无后端回退。此回放仍由诊断脚本分开计算 48 个 K/V 投影的偏置。

Step 287294.0 took 623 seconds on one RTX 4090 on cscg-qh04. Jittor [4be74ff37](https://github.com/King-Wood-Shen/jittor/commit/4be74ff3705830476ce5d45d53b62574e7612482) handled grouped heads within the explicitly selected math backend for unmasked BF16 inference with `JITTOR_TORCH_GQA_MATH=1`. Causal and noncausal CUDA regressions passed. Using the fixed prefix and 336 adapter tensors above, all 264 observations and every score across 180 positions matched exactly with no backend fallback. The probe still added bias separately for the 48 K/V projections.

- 287294.0 regression.log SHA-256 `005bad53bd480b9a45f28e3f04da29b570253f23b768f2779102158cc5e91788`
- 287294.0 jittor.json SHA-256 `e065f8574bbb28801029dca216ee5d1f7ef152e2e21a5c4e9d5fb5563eb4e039`
- 287294.0 jittor.log SHA-256 `ee6a249a54ac3e1e3b2c1e9319a0b796e3f2f3bf62a1c6f835ebe3182895af2d`

## 两步梯度复核 / Two-update gradient comparison

[逐项统计与摘要](dpo-gradients-327802.json)。单张 RTX 4090 上的 327802.0 使用固定顺序的 BF16 注意力反向矩阵乘法，后端回退为零。两批输入和初始参数均与原生 278559.0 完全一致。对每步 4399104 个梯度值使用绝对与相对容差各 0.01，分别有 469 和 30322 个超差，零值位置分别有 4 和 102 处不同。第二步损失在容差内，梯度范数与奖励差超差。672 个优化器矩张量均有限，尚未证明状态一致。

327835.0 在另一项单卡诊断中用同一批数据重复原生末层注意力反向计算 16 次。其中一次的 Q 梯度有 3 个值与初次计算不同，K 和 V 梯度全部一致。单分片下 Q 梯度与正向遍历的矩阵乘法完全一致。这项局部结果不足以解释训练差异。两项均为诊断，未增加官方通过数。

[Counts and digests](dpo-gradients-327802.json). Step 327802.0 used ordered BF16 matrix multiplication for attention gradients on one RTX 4090 with zero backend fallbacks. Both input batches and the initial parameters matched native step 278559.0 exactly. With absolute and relative tolerances of 0.01 each, 469 and 30,322 of 4,399,104 gradient values exceeded tolerance at the two updates. Zero masks differed at 4 and 102 elements. Second-update loss was within tolerance. Gradient norm and reward margin were outside tolerance. All 672 optimizer moment tensors were finite. State agreement remains open.

In a separate single-GPU diagnostic, step 327835.0 repeated the native final-layer attention backward pass 16 times on identical inputs. One repetition differed from the initial Q gradient at three elements. K and V gradients matched throughout. With a single key split, Q gradients matched forward-order matrix multiplication exactly. This local result cannot account for the training discrepancy on its own. Neither diagnostic adds a passing official test.
