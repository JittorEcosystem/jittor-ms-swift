# A 组分类原例 / A-group classification original

固定上游 / Fixed upstream: [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。

最新 / Update: 下文停滞描述对应历史 `246783.0`。正式复测 `251900.0` 已完成固定环境的 L1/L3；[新验收记录](a-cls-llm-prefetch-fixed-20261209.md)保留完整状态证据。以下原件与失败历史继续保留。 / The stall below is historical; formal `251900.0` now completes pinned-runtime L1/L3. See the [new acceptance](a-cls-llm-prefetch-fixed-20261209.en.md); original artifacts and failures are preserved.

## 中文

范围仅为 [`tests/train/test_cls.py::test_llm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_cls.py#L14)，使用原例的 Qwen2.5-1.5B-Instruct、JD 分类数据 #2000、LoRA、batch 2、梯度累积 4 和一轮训练配置。

独立原生 PyTorch 与 Jittor 候选分别在单张 NVIDIA RTX 4090 上完成未修改断言的官方 pytest，JUnit 各为 1 通过、0 失败、0 错误、0 跳过。两侧完成原例训练循环、checkpoint 保存及 checkpoint 推理；Jittor 的 Trainer 全局步数达到 248，推理输出 20 条。候选使用 CUDA 设备且后端回退配置为 error。先前缺少真实 TensorBoard SummaryWriter 的失败保留；加入任务私有 tensorboardX 2.6.5 后复测通过，并验证真实 event 文件生成。

本记录保留原例 JUnit、保存和推理流程的限定 L1 事实。12 月 9 日补充审计发现候选参数更新在 step 50 后停滞，因此撤回此前对原例完整训练 L3 通过的表述；训练更新阶段待修复复测。L2 匹配输入数值比较尚未完成：两侧保存的 20 条验证输入一致，但原生 Transformers 4.48.3 的尾批步数规则得到 247 步，候选 4.56.2 得到 248 步；首步 loss 也不同，不能将独立训练后的指标直接作为轨迹等价证据。独立匹配初始状态的训练对照仍未证明。未测同步性能与完整显存峰值，不声明 L4 通过。整项官方单测清单仍未完成。原始日志、JUnit、设备/资产身份及 checkpoint 回执在仓外保存。

12 月 9 日原件补充：候选 checkpoint-50/100/150/200/248 的 adapter 文件 SHA256 均为 `8598824606d0820db0368f2d570e733b1b75c9f59b96ca8f3bf8f4c19e0ac5ea`；checkpoint-50 与 checkpoint-248 的 393 个优化器参数状态均停在 step 50。第 55 步起的梯度范数日志持续为 0。这是实际更新停滞，不能仅凭 Trainer 全局步数和绿色 JUnit 证明完整训练。原生的不同 checkpoint 有参数变化。

相同 20 条原例验证输入上，原生预测正确 18/20，候选 19/20；仅第 14 条预测不同，候选在该条上正确。这是有限任务质量事实，不设置事后准确率门槛，也不证明严格 L2 或训练轨迹等价。详见[训练停滞审计](a-cls-training-update-stall-20261209.md)及[机器可读证据](a-cls-training-update-stall-20261209.json)。

## English

This record covers only the linked `tests/train/test_cls.py::test_llm` node, with its original Qwen2.5-1.5B-Instruct, JD classification #2000, LoRA, batch size 2, accumulation 4 and one-epoch configuration.

Independent native PyTorch and Jittor runs each completed the unchanged official pytest on one NVIDIA RTX 4090: one pass, zero failures, errors or skips. Both completed the training loop, checkpoint saving and original checkpoint inference. Jittor reached checkpoint 248 and produced 20 inference rows, using CUDA with backend fallback configured as error. The prior missing real TensorBoard SummaryWriter failure is retained. The retest used task-private tensorboardX 2.6.5 and verified creation of a real event file.

The original JUnit/save/inference workflow remains recorded as bounded L1. The December 9 audit found parameter updates stalled after step 50, so the former L3 training acceptance is withdrawn pending repair and retest. Matched-input L2 remains open. The 20 retained validation inputs match, but native Transformers 4.48.3 and candidate 4.56.2 handle the accumulation remainder differently, producing 247 and 248 planned steps. First-step losses also differ. Metrics from these independently trained checkpoints do not establish matched-initial-state trajectory parity. Synchronized performance and full-process peak memory have not been measured; no L4 pass is claimed. The full official inventory remains incomplete. Raw logs, JUnit, placement/asset identities and checkpoint receipts are retained outside the repository.

December 9 artifact audit: candidate adapters at checkpoints 50/100/150/200/248 share SHA256 `8598824606d0820db0368f2d570e733b1b75c9f59b96ca8f3bf8f4c19e0ac5ea`; all 393 optimizer parameter states at checkpoints 50 and 248 remain at step 50. Logged gradient norms are zero from step 55 onward. This is an actual update stall; Trainer global steps and green JUnit do not prove complete training. Native checkpoints contain changed parameters.

On the same 20 original validation inputs, native predicts 18/20 correctly and candidate 19/20. Only the 14th prediction differs, with candidate correct. These are bounded task-quality facts, without a post-hoc accuracy threshold or strict L2/trajectory acceptance. See the [update-stall audit](a-cls-training-update-stall-20261209.md) and [machine-readable evidence](a-cls-training-update-stall-20261209.json).
