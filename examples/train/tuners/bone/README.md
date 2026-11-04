# BoNE 微调

`bone_acceptance.py` 调用固定版 ms-swift 的公开 `SwiftSft` 流程，并通过
`tuner_type='bone'` 走 `BoneConfig`。在获准的 CUDA 节点上使用已有 Qwen2-0.5B
Base、四行 JSONL 与 FP32，分别运行 `train` 和 `reload` 两个新进程：

1. 检查 `requires_grad` 集合仅包含 PEFT `bone_block` 参数，记录每步全部 BoNE
   参数梯度，并校验每个允许参数在三个优化步都发生变化、冻结参数保持逐位不变。
2. 通过 Swift Trainer 保存 `checkpoint-3`，随后用独立进程的
   `get_model_processor` 和 `Swift.from_pretrained` 重载；逐项校验重载张量哈希与
   保存前最终张量一致。

模型、数据、缓存、训练输出和结果均应位于仓库外。此脚本只记录一个受限 CUDA
   代表配置，不表示 BoNE 的其他模型、target module、精度或初始化方式已经覆盖。
