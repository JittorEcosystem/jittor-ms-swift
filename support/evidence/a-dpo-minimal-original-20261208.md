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
