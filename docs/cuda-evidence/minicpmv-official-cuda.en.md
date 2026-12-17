# MiniCPM-V-4.6 CUDA training validation

[简体中文](minicpmv-official-cuda.md) · [Per-step metrics](minicpmv-official-cuda.json) · [Reproduction](../../tools/task_minicpmv_cuda/README.md)

The official MiniCPM-V example at Swift commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` uses `OpenBMB/MiniCPM-V-4.6` and the handwritten LaTeX OCR subset. The run used 19,987 training and 13 evaluation samples, one RTX 4090, BF16 LoRA, a microbatch size of 1, 16 accumulation steps, a maximum length of 2048, and one epoch.

| Run | Slurm step | Node | Optimizer updates | Evaluations | Final evaluation loss | Final token accuracy |
|---|---|---|---:|---:|---:|---:|
| Native PyTorch CUDA | `226856.0` | `cscg-qh09` | 1250 | 25 | 0.06818645 | 98.5294% |
| Jittor CUDA | `242459.0` | `cscg-qh13` | 1250 | 25 | 0.07530473 | 98.5294% |

The Jittor run resumed model, optimizer and scheduler state from step 100 and completed the remaining updates. It recorded zero backend fallbacks and finite nonzero changes in all 372 LoRA tensors. The CUDA depthwise convolution with 6,144 channels and kernel size four uses slice-based multiply-adds and FP32 accumulation with BF16 output. Four workers prefetch raw examples, and the training thread tokenizes and collates tensors.

The final `adapter_model.safetensors` was archived and matched SHA256 `1efa9c82d95ee0222db463380103b145bc8b2543cfeaa754c4110a4b280ba5b6`.

[Official training script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/minicpmv/train.sh)
