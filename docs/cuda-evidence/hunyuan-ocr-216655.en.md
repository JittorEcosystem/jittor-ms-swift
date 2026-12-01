# Hunyuan-OCR single-GPU CUDA acceptance

The pinned official training script completed one epoch on one RTX 4090 with both runtimes. Slurm jobs `216124` / `216655`, in PyTorch and Jittor order, both ended `COMPLETED 0:0`. Each completed 1,250 optimizer steps, 25 evaluations, and the final checkpoint save. The Jittor run recorded zero fallbacks and 336 changed LoRA parameters.

Both runs used `Tencent-Hunyuan/HunyuanOCR`, the official handwritten LaTeX OCR subset, BF16 LoRA, eager attention, a frozen vision encoder and aligner, train and evaluation batch sizes of four, four accumulation steps, a sequence limit of 4,096, and four DataLoader workers. The split had 19,987 training examples and 13 evaluation examples. The Jittor workers prefetched raw examples and the training thread performed tensor encoding and collation. Both verified the same model shard and configuration hashes.

| Evaluation step | PyTorch loss / token accuracy | Jittor loss / token accuracy |
|---:|---:|---:|
| 50 | 0.483186 / 81.49% | 0.490433 / 82.26% |
| 250 | 0.225739 / 91.52% | 0.208655 / 93.32% |
| 500 | 0.192702 / 93.06% | 0.200431 / 93.83% |
| 750 | 0.226412 / 92.80% | 0.176520 / 94.09% |
| 1,000 | 0.219711 / 93.06% | 0.180254 / 94.09% |
| 1,250 | 0.231417 / 92.80% | 0.177356 / 93.32% |

The paired CUDA batch used the same 497-token normalization. PyTorch and Jittor losses were 0.20224200 and 0.20221329. The gradient norms were 1.27380292 and 1.29495689, with non-null gradients for 336 LoRA tensors on each side. The CUDA per-axis bicubic interpolation probe compared outputs and input gradients with the independent PyTorch reference. The tested compatibility path bounds the temporary eager attention allocation of the frozen vision encoder with query chunking.

The covered scope is the single-GPU training configuration above. Per-tensor model gradient values, fresh-process checkpoint resume, and synchronized performance were unmeasured.

[Official training script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/hunyuan_ocr/train.sh) · [Machine-readable receipt](hunyuan-ocr-216655.json) · [Reproduction notes](../../tools/task_hunyuan_ocr_cuda/README.md) · [Runner](../../tools/task_hunyuan_ocr_cuda/run.sh)
