# CUDA-26：Qwen2 Base 对话 LoRA SFT

[English](CUDA-26.en.md)

本记录覆盖 `examples/train/base_to_chat` 的一个 CUDA 配置：Qwen2-0.5B Base、公开 Swift 4.5.2、LoRA（rank 8、alpha 32），使用 3 条训练对话完成 1 次更新，并在 1 条独立留出对话上生成评估。模型和 4 条 fixture 均从本地缓存/获批历史输入读取；fixture SHA256 为 `f38c7295…fec5a65af`。

作业 `153785` 在 RTX 4090（SM89）上执行，Jittor/compat 源码为 `f82913e38fbf0487e64a898449a75e1021e520c4`，Swift 上游为 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。训练产生有限 loss `4.05692768`，更新 1 步，336 个可训练 LoRA 张量均发生变化。实际 loss 输入标签同时观察到监督 token（4）和 `-100` mask（1）。

留出样本 `5b11ea2384e142c0` 的参考为“你好。”，生成文本为 “Hello is a greeting that is used to”；本次 ROUGE-L 和 BLEU-4 均为 0。原始 `model.generate` token IDs 与 Swift 序列化文本指标分开记录。完整运行、checkpoint 和逐项回执保存在远端 `tasks/CUDA-26/runs/base-chat-generate-153785/`，验证摘要为其中的 `validation-summary.json`。

这是单步、4 条短对话、一个本地 Qwen2 Base 配置的集成证据，不代表训练质量、性能、所有 Base 模型、OCR 或 Qwen2.5-VL 支持。Slurm 最终作业状态因任务脚本对 Swift 版本化输出路径的旧假设而为 FAILED；使用修正后的验证器检查已完成训练/生成产物后，结果为 `passed`。未重新训练。
