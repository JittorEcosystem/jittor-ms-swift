# REAL training run and stop record on RTX 4090

[中文](real-4090-run.md) · [Feature and hardware support](../support.en.md)

**Status: Partial training execution, paused under the 48-hour runtime budget.** The full official recipe calls for 2,500 optimizer updates. Full acceptance remains pending.

| Item | Run record |
|---|---|
| Official entry point | [`examples/train/grpo/internal/real.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/real.sh), Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` |
| Configuration | Full BF16 Qwen3-1.7B training, the 5,000-sample NuminaMath-TIR recipe, two RTX 4090s for training and one for rollout, batch size 8 per training device, gradient accumulation 1, 4,096-token completion limit, and ZeRO-2. For recovery across allocations, the candidate used CPU optimizer offload, an extra checkpoint at step 2, and a 32-step checkpoint interval. |
| Baseline and first step | PyTorch Step `234929.0` and Jittor Step `241088.0` both completed the first optimizer update. The stochastic completions differed and prevent a direct comparison of first-step gradients. Separate fixed-input checks covered REAL loss gradients in Step `242596.0` and short-sequence loss and sampled gradients on the original model in Step `242722.0`. |
| Continuous training | Jittor Step `243089.0`, completed **229 of 2,500** steps. Stopped under the runtime budget on 2026-12-07 at about 09:01 China Standard Time. Slurm reported `CANCELLED` after 11:21:31. Recent throughput was about 2.7 minutes per step. Roughly 100 training hours remained, plus queue and recovery time. |
| Recovery artifacts | The step 192 checkpoint was backed up to the login node, at about 69 GiB, and passed SHA-256 verification (`290f286ae487848443eb2eecd8f8f348797e6cc9f2affaf06675c985264efe35`). The archive manifest lists the model, both ZeRO-2 optimizer shards, scheduler, RNG and Trainer state. Archive contents and the step were checked. Restoring this full-model checkpoint in a new allocation remains untested. |

## Issues observed during validation

| Step | Finding and action |
|---|---|
| `235891.0` | Reference logits temperature scaling attempted a single allocation of about 7.1 GiB and ran out of GPU memory. The candidate tiles selected-token log-probabilities and gradients and retains the original generation configuration. |
| `241302.0`, `241465.0`, `241754.0` | Later updates hit GPU out-of-memory errors in variable-length FlashAttention, saved activations and SwiGLU backward. The candidate tiles KV heads and offloads saved activations and selected gradients in the recomputation path. |
| `242169.0`, `242326.0` | The second CPU Adam update exposed optimizer moments on the GPU. A follow-up using the actual extension verified two updates after the fix. |
| `242342.0`, `242471.0`, `242902.0` | Host memory limits were exceeded. One attempt reached step 16 and stopped during saving. Another stopped at the next save before backup finished, and Slurm cleared the node's temporary directory. The later run used a 360 GiB host allocation, per-tensor saving and a 32-step checkpoint interval. |

Raw logs and checkpoints remain on the cluster. The repository records the validation scope, Step IDs and limitations. Partial execution does not count as full official acceptance. Full-run quality and performance remain unverified.
