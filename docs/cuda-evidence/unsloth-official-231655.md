# Unsloth 官方 LoRA 配方 CUDA 验证

固定版 Swift 的 `examples/train/tuners/unsloth/train.sh` 在单张 RTX 4090 上使用原 Qwen2.5-7B-Instruct、`swift/self-cognition#1000`、BF16、LoRA rank 8、alpha 32、每设备批大小 1、梯度累积 16 和 1 个 epoch。Jittor 复测保留这些训练参数，每 20 步写一次中间 checkpoint，使用 Trainer 的本地日志和 checkpoint 记录验收结果。

| 验证 | PyTorch Step | Jittor Step | 结果 |
| --- | --- | --- | --- |
| 相同输入首步对照 | `231643.0` | `231646.0` | 16 个 microbatch 的输入哈希均一致。loss 为 3.14469 和 3.12559，梯度范数为 6.65375 和 6.62441。逐批 loss 最大绝对差 0.00256。 |
| 官方完整训练 | `229380.0` | `231655.0` | 均退出 0，完成 63 步和 epoch 1.0。全程训练 loss 分别为 0.82007 和 0.81663。 |

Jittor 完整作业验证了有限 loss 和非零梯度，最终 checkpoint 的 LoRA B 权重包含非零值，后端回退计数为 0。按每秒 `nvidia-smi` 采样，峰值显存为 16,532 MiB，Slurm Step 用时 34 分 20 秒。先前 `231626.0` 虽退出 0，梯度范数为零，未计入通过。对齐输入后的首步另行验证了真实 LoRA 更新。

两端使用 Unsloth 2026.8.20、Unsloth Zoo 2026.11.13 和 Transformers 4.56.2。固定输入对照的两端均装有 PEFT 0.18.1。完整 PyTorch 基线使用 PEFT 0.22.0，完整 Jittor 使用 PEFT 0.18.1。完整训练的 loss 是两次独立运行的摘要。Jittor 使用任务局部 eager 环境和 Jittor 重入回放覆盖可训练参数。量化、MoE、Inductor 和加速比不在此验收范围内。

[复现入口](../../tools/task_unsloth_cuda/run_official.sh) 使用 Python 3.11 的原生基线环境、原模型快照、固定版 Swift checkout、Jittor 提交 `f9f543e78bd135b73ce2a4d032cc1c7bfacba1a7` 和上述版本的离线 wheel。脚本开头列出了对应环境变量，在单张 RTX 4090 的 Slurm Step 中用 `bash` 执行。

[英文证据](unsloth-official-231655.en.md)
