# Thinking-model fine-tuning on CUDA / 推理模型微调 CUDA 验收

The bounded validation ran the [three official Swift scripts](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model) on one RTX 4090 per run. PyTorch ran before Jittor for each script. The original models, datasets, templates, BF16 LoRA rank 8, gradient accumulation of 16 and the 2048-token limit were retained. The launcher used serial data loading, held out 1% for evaluation, and scheduled evaluation and saving at the third optimizer update.

限定验收在单张 RTX 4090 上依次运行 PyTorch 和 Jittor，执行上述三个官方脚本。保留原模型、数据集、模板、BF16、LoRA rank 8、梯度累积 16 和 2048 token 上限。数据加载使用串行模式，留出 1% 作为评估集，在第三次优化器更新时评估并保存。

| Official script / 官方脚本 | Slurm Step | PyTorch eval loss | Jittor eval loss | PyTorch / Jittor peak GiB |
|---|---|---:|---:|---:|
| qwen3_demo1.sh | 209846.0 | 1.10293615 | 1.10214794 | 18.29 / 19.71 |
| qwen3_demo2.sh | 209909.0 | 1.33501732 | 1.33942616 | 18.29 / 19.76 |
| deepseek_r1.sh | 209909.0 | 1.64152300 | 1.63625264 | 18.52 / 19.65 |

The pinned `ignore_empty_think` implementation assigned zero weight to the empty thinking block and unit weight to the answer and nonempty reasoning in a focused fixture. The saved qwen3_demo2 evaluation dataset contained a `/no_think` example in both runtimes. For qwen3_demo2 and deepseek_r1, all 252 saved LoRA B tensors were finite and nonzero in both runtimes.

定向样例确认，固定版本的 `ignore_empty_think` 给空思考段赋权 0，给答案与非空推理赋权 1。qwen3_demo2 两端保存的评估集均包含 `/no_think` 样本。qwen3_demo2 和 deepseek_r1 两端保存的 252 个 LoRA B 张量均为有限值且非零。

## Reproduction / 复现

Use the pinned Swift checkout with Transformers 4.56.2 and Liger 0.6.5. In each backend environment, expose one allocated GPU and use [run.sh](../../tools/think_model_cuda/run.sh). Run [checkpoint.py](../../tools/think_model_cuda/checkpoint.py) in a PyTorch environment against the resulting output directory. The Jittor entrypoint enables the Torch shim through the runtime environment and checks for backend fallbacks. Use Trainer's progress flag so the trainer selects the appropriate callback.

使用固定 Swift checkout、Transformers 4.56.2 和 Liger 0.6.5。每个后端环境仅暴露一张已分配的 GPU，通过上述脚本运行。使用 PyTorch 环境对输出目录执行 checkpoint 检查。Jittor 运行环境启用 Torch shim，入口检查后端 fallback。关闭进度条时使用 Trainer 参数，由 Trainer 选择对应回调。

The evidence covers three updates, evaluation and adapter saving. Full-epoch training, resume, and other hardware require their own evidence.

验收范围为三个优化步、评估和 adapter 保存。完整 epoch、续训及其他硬件需要单独验证。
