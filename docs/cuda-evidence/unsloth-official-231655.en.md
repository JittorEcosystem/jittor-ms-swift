# Official Unsloth LoRA training on CUDA

The pinned Swift `examples/train/tuners/unsloth/train.sh` used one RTX 4090, the original Qwen2.5-7B-Instruct, `swift/self-cognition#1000`, BF16, LoRA rank 8 and alpha 32, a per-device batch size of 1, 16 gradient accumulation steps, and one epoch. Jittor retained these training parameters, saved an intermediate checkpoint every 20 steps, and used local Trainer logs and checkpoints as evidence.

| Check | PyTorch step | Jittor step | Result |
| --- | --- | --- | --- |
| First update on identical inputs | `231643.0` | `231646.0` | Input hashes matched for all 16 microbatches. Loss was 3.14469 and 3.12559, and gradient norm was 6.65375 and 6.62441. The maximum absolute microbatch loss difference was 0.00256. |
| Full official training | `229380.0` | `231655.0` | Both exited zero and reached step 63 and epoch 1.0. Their mean training losses were 0.82007 and 0.81663. |

The full Jittor run verified finite loss, nonzero gradients, and nonzero LoRA B weights in the final checkpoint. It recorded zero backend fallback. Peak GPU memory was 16,532 MiB with one-second `nvidia-smi` sampling. The Slurm step took 34 minutes and 20 seconds. Earlier step `231626.0` exited zero with a zero gradient norm and was excluded. The matching-input first update separately verified an actual LoRA weight change.

Both runtimes used Unsloth 2026.8.20, Unsloth Zoo 2026.11.13, and Transformers 4.56.2. Both matching-input runs used PEFT 0.18.1. The full PyTorch baseline used PEFT 0.22.0 and the full Jittor run used PEFT 0.18.1. The full-run losses summarize independent runs. Jittor used a task-local eager runtime and its reentrant replay for trainable parameters. Quantization, MoE, Inductor, and speedup claims are outside the verified scope.

The [reproduction entrypoint](../../tools/task_unsloth_cuda/run_official.sh) uses the Python 3.11 native baseline environment, the original model snapshot, the pinned Swift checkout, Jittor commit `f9f543e78bd135b73ce2a4d032cc1c7bfacba1a7`, and offline wheels for the recorded versions. Set the environment variables listed at the top of the script and run it with `bash` in a one-RTX-4090 Slurm step.

[中文证据](unsloth-official-231655.md)
