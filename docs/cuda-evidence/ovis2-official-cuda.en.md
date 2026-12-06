# Ovis2.5-2B CUDA training validation

[简体中文](ovis2-official-cuda.md) · [Per-step metrics](ovis2-official-cuda.json) · [Validation tools](../../tools/task_ovis2_cuda/README.md)

Both runs used the official Ovis2 training script at Swift commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, the same `AIDC-AI/Ovis2.5-2B` snapshot, and the handwritten LaTeX OCR subset. The configuration used training and evaluation microbatches of 16, one accumulation step, a maximum sequence length of 4096, BF16 LoRA, FlashAttention, and padding-free batching.

| Run | Slurm step | Node | GPU | Optimizer updates | Evaluations | Final evaluation loss | Final token accuracy |
|---|---|---|---|---:|---:|---:|---:|
| Native PyTorch CUDA | `243830.0` | `cscg-qh17` | 1 RTX 4090 | 1250 | 25 | 0.02628184 | 99.2647% |
| Jittor CUDA | `243863.0` | `cscg-qh17` | 1 RTX 4090 | 1250 | 25 | 0.03630515 | 99.2647% |

The Jittor run encoded images separately in the frozen vision tower and concatenated the outputs in their original order. It deduplicated integer vision-window indices on the host and returned them to the original device. Model computation ran on CUDA. The runtime recorded zero backend fallbacks and finite nonzero updates in 392 LoRA tensors.

The final adapter was archived and matched SHA256 `e217151a6fc202d1d42add816e188126d9a0847ca0fbfb7ed944535ba06526c3`.

[Official training script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/ovis2/train.sh)
