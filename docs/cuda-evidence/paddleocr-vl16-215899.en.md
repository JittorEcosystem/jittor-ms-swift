# PaddleOCR-VL-1.6 single-GPU CUDA validation

The official `train.sh` completed 125 optimizer updates, three evaluations and a final checkpoint on one RTX 4090. PyTorch job `215005` and Jittor job `215899` both reached Slurm state `COMPLETED 0:0`. The Jittor receipt records updates to 252 LoRA parameters and zero operator fallbacks.

Both runs used Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, PaddleOCR-VL-1.6, the handwritten LaTeX OCR subset, BF16 LoRA, FlashAttention 2, padding-free batches, training and evaluation batch sizes of 16, a sequence limit of 4096 and four DataLoader workers. The split contained 1,987 training and 13 evaluation examples. The four Jittor workers prefetched raw rows while the training thread ran the original encoder and collator.

| Metric | PyTorch | Jittor |
|---|---:|---:|
| First update loss | 2.836418 | 2.854545 |
| First update gradient norm | 25.388855 | 24.593288 |
| Optimizer updates | 125 | 125 |
| Step 50 eval loss / token accuracy | 0.474652 / 85.71% | 0.566327 / 82.40% |
| Step 100 eval loss / token accuracy | 0.219148 / 92.09% | 0.213010 / 93.62% |
| Step 125 eval loss / token accuracy | 0.200090 / 93.37% | 0.200255 / 93.62% |
| Training runtime (seconds) | 39.96 | 1021 |
| Sampled GPU memory peak (MiB) | 5464 | 4651 |

The fixed-batch comparison reused identical tokens, labels, positions and images. The vision FA2 kernel with head dimension 72 matched the native replay on the same Q/K/V element for element. After correcting the handoff of text FA2 views, fixed-batch loss was 2.836364 on Jittor and 2.851076 on PyTorch, with 252 LoRA gradients on each side. The table includes the difference at step 50.

Coverage includes the selected single-GPU workflow, task quality, multiple updates and checkpoint saving. Full tensor-by-tensor gradient coverage, fresh-process checkpoint recovery and a synchronized performance benchmark were unmeasured. Training runtimes include compilation and training overhead, and memory figures are one-second `nvidia-smi` samples.

[Official training script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/paddle_ocr/train.sh) · [Machine-readable receipt](paddleocr-vl16-215899.json) · [Reproduction instructions](../../tools/task_paddleocr_cuda/README.md) · [Launcher](../../tools/task_paddleocr_cuda/run.sh)
