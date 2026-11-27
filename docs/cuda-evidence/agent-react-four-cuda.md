# DeepSeek ReAct on four CUDA GPUs / DeepSeek ReAct 四卡验证

Both runs used the fixed [official DeepSeek ReAct script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent/deepseek_r1.sh) with DeepSeek-R1-Distill-Qwen-1.5B, BF16 full fine-tuning, the original function-calling dataset, ReAct loss weights, packing, FlashAttention and the original 8192-token limit. Each run used four RTX 4090 GPUs on one node with DeepSpeed 0.19.7 ZeRO-2 and two microbatches per rank per update. The global accumulation remained eight microbatches. Training was bounded to three optimizer updates with evaluation and saving at step 3.

两侧均使用固定官方 DeepSeek ReAct 脚本及原 DeepSeek-R1-Distill-Qwen-1.5B 权重，保留 BF16 全参微调、原工具调用数据集、ReAct 损失权重、packing、FlashAttention 和 8192 token 上限。每侧在同一节点使用四张 RTX 4090 和 DeepSpeed 0.19.7 ZeRO-2，每个 rank 每次更新累积两个微批，全局仍为八个。验证限定三个优化步，第 3 步执行评估和保存。

| Check / 检查 | Native PyTorch / 原生 PyTorch | Jittor CUDA |
|---|---:|---:|
| Optimizer steps / 优化步 | 3 | 3 |
| Evaluation loss as reported by Swift / Swift 报告的验证 loss | 5.60572004 | 5.60631752 |
| Evaluation token accuracy / 验证 token 准确率 | 0.72863745 | 0.72821586 |
| Checkpoint weight slices with observed changes / 确认更新的参数切片 | 4/4 | 4/4 |
| Peak GPU memory reported by Swift / Swift 报告的峰值显存 | 13.30 GiB | 19.25 GiB |

The candidate verified native BF16 variable-length FlashAttention forward and backward on each GPU before training. All four Jittor NCCL ranks exited zero, each ZeRO-2 AdamW state partition reached step 3, and each rank recorded zero backend fallbacks. An independent reference process read and compared 128×128 checkpoint slices from the first attention projection, middle and last MLP projections, and output head against the original checkpoint. This covers the three-update workflow and aggregate evaluation. Matched per-batch optimizer trajectories, a full two-epoch run, resume and performance remain unverified. The [earlier memory failures](agent-react-cuda-diagnostic.md) remain recorded.

Jittor 先逐卡验收原生变长 BF16 FlashAttention 前反向，再启动训练。四个 NCCL rank 均退出 0，各 ZeRO-2 AdamW 状态分片均达到第 3 步，各 rank 的后端 fallback 均为 0。独立原生进程对比了首层注意力投影、中间和末层 MLP 投影及输出头的 128×128 参数切片，确认实际更新。结果覆盖三步训练工作流和总体评估。逐批配对优化器轨迹、完整两轮训练、续训及性能待验。早期显存失败保留在上述诊断页。

## Reproduction / 复现

Use the pinned Swift checkout and Transformers 4.56.2, Liger 0.6.5 and Triton 3.6.0. The reference uses PyTorch 2.11.0+cu130 with FlashAttention 2.8.3. The candidate uses Jittor 2.0.2, its Torch shim and the source-pinned Jittor DeepSpeed adapter. Apply the [tensor reconstruction](agent-hermes-lora-cuda/tensor-reconstruction.patch), [checkpoint backward](agent-hermes-lora-cuda/checkpoint-backward.patch), [ATen sum_out](agent-react-four-cuda/sum-out-7e53de621.patch) and [large-gradient norm](agent-react-four-cuda/react-grad-norm.patch) source patches to the isolated candidate runtime. Use FlashAttention source revision `060c9188beec3a8b62b33a3bfa6d5d2d44975fab`.

使用上述固定 Swift 源码及依赖版本。候选端在隔离运行时应用上述四个补丁，并安装固定 DeepSpeed 版本的 Jittor adapter。原生 FlashAttention 扩展使用上述源码提交。以下脚本仅用于此验证，不随默认运行时启用。

- Loss and AMP / 损失与 AMP: [chunked cross-entropy](agent-react-four-cuda/chunked_react_loss.py), [small CUDA comparison](agent-react-four-cuda/test_chunked_react_loss.py), [BF16 logits entrypoint](agent-react-four-cuda/run-react-chunked-bf16.py).
- Jittor ranks / Jittor 各 rank: [rank entrypoint](agent-react-four-cuda/run-react-four-jittor.py), [FlashAttention CUDA preflight](agent-react-four-cuda/test_react_flash.py), [ZeRO-2 configuration](agent-react-four-cuda/react-zero2-small-buckets.json).

Run the pinned shell recipe's `swift sft` arguments through `torchrun --standalone --nproc-per-node=4` with the BF16 logits entrypoint for the reference. For Jittor use `python -m jittor.distributed.launch --standalone --backend nccl --nproc-per-node 4 --keep-visible-devices` and the Jittor rank entrypoint. Keep all four allocated GPUs visible, and assign each Jittor rank its own `JITTOR_HOME`, `JITTOR_TORCH_EXTENSIONS_DIR` and Triton cache. Warm the four caches serially with the FlashAttention preflight. Point `JITTOR_FLASH_ATTN_JITTOR_SRC` at the pinned FlashAttention checkout. The candidate uses `DS_ACCELERATOR=cuda`, `auto_flush_ops=0`, `MSW_REACT_CLEAN_ALLOCATOR=1`, `JITTOR_FLASH_ATTN_JITTOR_REQUIRED=1`, `JITTOR_FLASH_ATTN_HEAD_DIMS=128` and `JITTOR_FLASH_ATTN_DTYPES=bf16`. Pass the same overrides to both runs:

复用固定 shell 的 `swift sft` 参数。原生端通过上述 torchrun 入口启动，Jittor 通过上述 NCCL 入口启动。两端均使用四张可见卡，Jittor 各 rank 使用独立缓存并串行预热。两侧追加同样的参数：

```text
--deepspeed <react-zero2-small-buckets.json> --gradient_accumulation_steps 2
--dataloader_num_workers 0 --max_steps 3 --eval_steps 3 --save_steps 3
--logging_steps 1 --output_dir <isolated-output>
```
