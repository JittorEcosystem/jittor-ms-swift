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
