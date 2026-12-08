# A 组分类原例 / A-group classification original

固定上游 / Fixed upstream: [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。

## 中文

范围仅为 [`tests/train/test_cls.py::test_llm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_cls.py#L14)，使用原例的 Qwen2.5-1.5B-Instruct、JD 分类数据 #2000、LoRA、batch 2、梯度累积 4 和一轮训练配置。

独立原生 PyTorch 与 Jittor 候选分别在单张 NVIDIA RTX 4090 上完成未修改断言的官方 pytest，JUnit 各为 1 通过、0 失败、0 错误、0 跳过。两侧完成训练、checkpoint 保存及原例 checkpoint 推理；Jittor 最终 checkpoint 为 248 步，推理输出 20 条。候选使用 CUDA 设备且后端回退配置为 error。先前缺少真实 TensorBoard SummaryWriter 的失败保留；加入任务私有 tensorboardX 2.6.5 后复测通过，并验证真实 event 文件生成。

本记录授予这一原例的 L1 功能通过，以及原例训练、保存、推理范围的 L3 通过。L2 匹配输入数值比较尚未完成：两侧保存的 20 条验证输入一致，但原生 Transformers 4.48.3 的尾批步数规则得到 247 步，候选 4.56.2 得到 248 步；首步 loss 也不同，不能将独立训练后的指标直接作为轨迹等价证据。独立匹配初始状态的训练对照仍未证明。未测同步性能与完整显存峰值，不声明 L4 通过。整项官方单测清单仍未完成。原始日志、JUnit、设备/资产身份及 checkpoint 回执在仓外保存。

## English

This record covers only the linked `tests/train/test_cls.py::test_llm` node, with its original Qwen2.5-1.5B-Instruct, JD classification #2000, LoRA, batch size 2, accumulation 4 and one-epoch configuration.

Independent native PyTorch and Jittor runs each completed the unchanged official pytest on one NVIDIA RTX 4090: one pass, zero failures, errors or skips. Both completed training, checkpoint saving and the original checkpoint inference. Jittor reached checkpoint 248 and produced 20 inference rows, using CUDA with backend fallback configured as error. The prior missing real TensorBoard SummaryWriter failure is retained. The retest used task-private tensorboardX 2.6.5 and verified creation of a real event file.

This grants bounded L1 workflow and L3 original training/save/inference coverage. Matched-input L2 remains open. The 20 retained validation inputs match, but native Transformers 4.48.3 and candidate 4.56.2 handle the accumulation remainder differently, producing 247 and 248 planned steps. First-step losses also differ. Metrics from these independently trained checkpoints do not establish matched-initial-state trajectory parity. Synchronized performance and full-process peak memory have not been measured; no L4 pass is claimed. The full official inventory remains incomplete. Raw logs, JUnit, placement/asset identities and checkpoint receipts are retained outside the repository.
