# Agent Hermes LoRA on CUDA / Agent Hermes LoRA 单卡验证

Swift source was pinned to [`ff512877`](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2). Both runs executed the linked [`loss_scale/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent/loss_scale/train.sh) on one RTX 4090 with Qwen2.5-3B, BF16, `AI-ModelScope/function-calling-chatml#10000`, Hermes template and token loss weighting, rank-8 LoRA, `embed_tokens` and `lm_head` in `modules_to_save`, length limit 2,048, and 16 gradient-accumulation microbatches. The launcher bounded verification to three optimizer updates and scheduled evaluation and saving at step 3.

Swift 源码固定至上述提交。双方均在单张 RTX 4090 执行链接中的 `loss_scale/train.sh`，使用 Qwen2.5-3B、BF16、`AI-ModelScope/function-calling-chatml#10000`、Hermes 模板与 token 损失加权、rank-8 LoRA、`modules_to_save` 中的 `embed_tokens` 和 `lm_head`、长度上限 2,048 以及 16 个梯度累积微批。启动器将验证限定为三个优化步骤，并在第 3 步评估和保存。

The native reference used PyTorch 2.11.0+cu130. Both used Transformers 4.56.2, Liger 0.6.5 and Triton 3.6.0. The candidate used Jittor 2.0.2 with the [tensor reconstruction fix at `507742d6c`](agent-hermes-lora-cuda/tensor-reconstruction.patch) and [checkpoint reverse-graph fix at `2f9748591`](agent-hermes-lora-cuda/checkpoint-backward.patch). It also used TensorBoardX 2.6.5, `--dataloader_num_workers 0` and `auto_flush_ops=0`. Liger stayed enabled. For weighted cross-entropy, Swift itself selects its per-token loss and reports that the fused Liger cross-entropy does not apply.

原生对照为 PyTorch 2.11.0+cu130。双方使用 Transformers 4.56.2、Liger 0.6.5 和 Triton 3.6.0。候选端使用 Jittor 2.0.2，应用上述张量重建和 checkpoint 反向图修复，使用 TensorBoardX 2.6.5、`--dataloader_num_workers 0` 和 `auto_flush_ops=0`。Liger 保持启用。计算加权交叉熵时，Swift 自身选取逐 token 损失，并报告 Liger 的融合交叉熵在此路径不生效。

| Check / 检查 | Native PyTorch / 原生 PyTorch | Jittor CUDA |
|---|---:|---:|
| Optimizer updates / 优化步 | 3 | 3 |
| Gradient norms / 梯度范数 | 8.33311, 3.74393, 3.38035 | 6.42026, 3.30604, 1.87825 |
| Evaluation loss, 94 samples / 94 条验证样本 loss | 1.02387369 | 1.02382481 |
| Evaluation token accuracy / 验证 token 准确率 | 0.80373028 | 0.80462317 |
| Nonzero LoRA B tensors at checkpoint-3 / 保存产物中非零 LoRA B 张量数 | 252/252 | 252/252 |
| Peak GPU memory reported by Swift / Swift 报告的显存峰值 | 19.90 GiB | 21.51 GiB |

Earlier candidate attempts exposed missing gradients with threaded data prefetch, and a CUDA OOM in the Liger RoPE backward path after switching to serial loading. The threaded attempt exited successfully but its 252 LoRA B tensors stayed zero. The accepted three-update training run passed with the runtime settings above. These are bounded workflow and aggregate evaluation results. Matched per-batch gradients and optimizer trajectories, restart, the two-epoch recipe and performance were not certified.

候选端早期实跑发现线程预取会干扰梯度模式。切换到串行加载后，首轮在 Liger RoPE 反向路径触发 CUDA OOM。线程版虽正常退出，但 252 个 LoRA B 张量全为零。应用上述运行设置后，三步训练及保存通过。此证据覆盖限定工作流和总体评估指标。逐批配对梯度及优化器轨迹、断点续训、完整两轮训练和性能尚待验证。
