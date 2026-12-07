# DeepSeek-OCR CUDA 验收

[English](deepseek-ocr-official-cuda.en.md) · [机器可读回执](deepseek-ocr-official-cuda.json)

固定 Swift 提交 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的官方示例使用 `deepseek-ai/DeepSeek-OCR`。单张 RTX 4090 上的 BF16 LoRA 训练使用 LaTeX OCR 手写子集。原生 PyTorch 作业 `218016` 和 Jittor 作业 `220343` 均完成 1,249 次更新和 25 次评估，最终评估 loss 分别为 0.025065 和 0.020649。Jittor 后端回退为零，首步 loss 通过原配方的 20% 相对容差。 [官方训练脚本](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr/train.sh)

单卡作业 `218033` 验证了原模型的流式和非流式推理。两端可见文本一致，流式原始 token 有差异。训练回执记录最终 checkpoint 已保存，公开证据范围包含训练、评估和独立的底模推理。 [官方推理入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr/infer.py)
