# CUDA-26：SFT 生成式评估

[English](CUDA-26.en.md)

本记录覆盖 `examples/train/predict_with_generate` 的一个 CUDA 配置。Qwen2-0.5B Base 经 LoRA SFT 更新 1 步后，在唯一留出对话上运行 `predict_with_generate`，限制新生成 token 数为 8，并记录 Swift 的 ROUGE/BLEU 指标及 `model.generate` 返回的原始 token 序列。

留出样本 `5b11ea2384e142c0` 的参考答案为“你好。”，模型生成 “Hello is a greeting that is used to”，ROUGE-L 和 BLEU-4 均为 0。预测、参考文本和样本 ID 可以通过实际 eval JSONL 唯一关联；原始生成 token ID 不与计算文本指标时重新编码的 token 混为一谈。完整证据位于远端 `tasks/CUDA-26/runs/base-chat-generate-153785/`。

该结果仅验证上述短样本的单次生成/指标链路，不代表生成质量或其他模型、数据和长度配置。Slurm 最终状态因收尾验证器假定错误的 Swift 输出路径标记为 FAILED；训练与预测产物经修正路径和样本关联校验后通过。
