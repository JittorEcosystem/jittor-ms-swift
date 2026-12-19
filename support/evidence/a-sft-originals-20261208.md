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
