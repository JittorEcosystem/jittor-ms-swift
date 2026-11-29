# Qwen3-VL training acceptance on RTX 4090

[简体中文](qwen3-vl-training-4090.zh.md) · [Reproduction](../../tools/task_qwen3_vl_cuda/README.md)

The runs use the pinned MS-Swift commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, the original public models and the original datasets. Independent CUDA references use PyTorch 2.11.0+cu130. Both candidates completed one BF16 LoRA epoch, evaluation and final checkpoint saving with zero DataLoader workers and one preprocessing process. The historical PyTorch references used four workers and four preprocessing processes.

| Recipe | RTX 4090 GPUs | Completed updates | Final training loss (Jittor / PyTorch) | Final evaluation loss (Jittor / PyTorch) | Final evaluation token accuracy (Jittor / PyTorch) |
|---|---:|---:|---:|---:|---:|
| mixed | 2 | 273 | 1.30462 / 1.30640 | 1.32186 / 1.32120 | 65.759% / 65.893% |
| ZeRO-3 | 4 | 625 | 0.02916 / 0.03006 | 0.01769 / 0.02910 | 99.796% / 99.796% |

<a id="mixed"></a>

## mixed.sh

Qwen3-VL-4B-Instruct with `packing=true`, FlashAttention, ZeRO-2 and a 4096-token maximum. Candidate `213552` and reference `209777` exited zero. The compatibility patch materializes contiguous variable-length attention inputs and both candidate ranks confirmed asynchronous execution was disabled. The same-input GPU preflight returned loss 1.96001 / 1.95701 with zero maximum difference in the sampled logits. BF16 FlashAttention Q/K/V gradient comparisons passed.

Earlier asynchronous runs recorded gradient norms of 90.222 at step 25 and 9.299 at step 58. The successful run recorded 0.40259 and 0.36845, respectively. All 264 stepwise norms from step 10 through 273 were finite, with a maximum of 2.37661. The final checkpoint contained 504 LoRA tensors with matching keys and shapes and finite values, and two optimizer shards. [Dual-GPU receipt](qwen3-vl-mixed-213552.json)

<a id="zero3"></a>

## zero3.sh

Qwen3-VL-30B-A3B-Instruct with Liger, BF16, grouped MoE and the original 0.001 router auxiliary loss coefficient. Both backends used the same temporary Swift patch to pass `router_logits` and the same microbatch size of 4, accumulation of 2 and global batch size of 32. The candidate uses CPU storage for parameter shards, sequential all-gather and disabled prefetch. Model computation runs on CUDA.

Candidate `212592` and reference `210532` exited zero. The comparison matched 126 training log steps and seven evaluations. The final evaluation auxiliary loss was 8.002130 / 8.002183. The final checkpoint contained 384 LoRA tensors with matching keys and shapes and finite values. All four optimizer shards loaded under Jittor with finite nonzero first and second moments. The reference archive remained available and its SHA-256 was recomputed when the checksum sidecar was missing. [Four-GPU receipt](qwen3-vl-zero3-212592.json)

## Scope

The receipts cover these two configurations, their CUDA workflow, task metrics and checkpoint saving. Independent-process resume, tensorwise training trajectory parity and synchronized performance remain unverified. GPU memory figures are `nvidia-smi` samples. The reproduction launcher received host checks for syntax, pinned source and patch applicability. GPU receipts come from the Slurm jobs above. The three other scripts, `mcore.sh`, `mcore_full.sh` and `transformers.sh`, were skipped, so the directory shows two of five scripts. Original logs, inputs and checkpoint archives are retained outside this repository.
