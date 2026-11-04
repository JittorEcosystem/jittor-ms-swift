# LLaMAPro on Qwen2-0.5B / Qwen2-0.5B 上的 LLaMAPro

This bounded validation runs the public `swift sft --tuner_type llamapro` path with two new blocks, three FP32 optimizer steps, and the already approved four-row JSONL. The callback only observes the public training lifecycle: it checks that the model exposes 26 layers, original layers stay frozen, both added blocks receive gradients and change, and the run completes exactly three steps. The saved adapter is reloaded in a fresh process with `swift infer`.

本项使用公开的 `swift sft --tuner_type llamapro` 入口，新增两个 block，以 FP32 完成三步优化，并复用已批准的四行 JSONL。回调只观测公开训练生命周期：检查模型层数为 26、旧层冻结、两个新增 block 均收到梯度并发生更新，且恰好完成三步。保存后的 adapter 另由全新进程通过 `swift infer` 重载。

Run `train.sh` after setting `MODEL`, `DATASET`, `OUTPUT_DIR`, and `CUDA33_METRICS` to verified task-local paths.
