# Cached-dataset CUDA runtime record

[中文](cached-dataset-runtime.md) · [English](cached-dataset-runtime.en.md)

## Result

The fixed representative configuration `CUDA-19 / 152927` completed the public ms-swift cached-dataset round trip: `swift export --to_cached_dataset true` created the HF cache, then `swift sft --cached_dataset` consumed that same cache for two CUDA LoRA steps. The audit callback confirmed the cached branch was called. Swift's `LazyLLMDataset` produced nonempty `input_ids` and `labels` for all four rows, each with four supervised tokens.

This scoped workflow is **complete**. The result applies only to the configuration below. The support matrix still follows the repository's official-test, per-node hardware-trace, and independent PyTorch-oracle gates; one CLI run does not establish CUDA support for all of ms-swift.

## Representative configuration and result

| Item | Recorded value |
|---|---|
| Downstream repository | `jittor-ms-swift`; installed repository SHA `f5c8e713d59e63499fdac6d5bab0bb50813a7f00` |
| Local delivery branch | `cuda/task-cached-dataset`; commit `f183038` |
| Official ms-swift | 4.5.2; source commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` |
| Jittor / jittor-compat | 2.0.2 / 2.0.2; both install identities point to VCS commit `0a23c2410cf3571e15200466b4caf4019f90d8cf`; all 1,175 / 191 hashed RECORD files verified, zero mismatches |
| Device and compiler | NVIDIA GeForce RTX 4090, SM89; CUDA/nvcc 12.2.140; g++ 11.5.0; CPython 3.11 |
| Installed Swift source identity | SHA256 for `cached_dataset.py`, `sft.py`, and `utils.py` respectively: `53bc638483ccbabdceede2b712c65733171c5c28854009045cb675c58709c44e`, `024ff2ff4e6755a07c30bcc3dd081106816b31fbb30169d9e27125f0b67be7d0`, `3094be26e265bdd672c3e5f4c44a69c5cd6e42d5fa7ccc2a42a39a29aa77fdc5`; each matched the pinned source snapshot |
| Model | Existing local Qwen2-0.5B; 494.5734M total parameters, 540,672 trainable LoRA parameters |
| Data | Fixed four-row JSONL, SHA256 `f38c72953cf933f85bf12abd50d56ed5d7fe1ec13d4a5952c1d2296fec5a65af`; no model or data downloads |
| SFT arguments | FP32; `fp16=false`, `bf16=false`, `gradient_checkpointing=false`; `adamw_torch`; SDPA; LoRA rank 4, targets `q_proj,k_proj,v_proj,o_proj`; batch size 1; learning rate `1e-4`; at most 2 steps |
| Training result | Job `152927`, Slurm `COMPLETED 0:0`, elapsed 3m 46s; CUDA `cuda:0`; loss `3.827369 → 2.472368`; grad_norm `86.163254`, `76.845062` (both finite); 192 LoRA tensors changed |

The actual cache path was `.../runs/cached-dataset-20261104-a/cache/train`. Raw cache columns are `messages,dataset,lengths`; ms-swift creates `input_ids,labels` through `LazyLLMDataset` when SFT accesses samples. The absence of `input_ids` in the raw on-disk cache is expected for this public flow.

## Failed attempts and fixes

| Job | Observation | Classification and action |
|---|---|---|
| `152779` | The command specified `torch_dtype=float32`, but runtime `args.json` still had `fp16=true`, `gradient_checkpointing=true`, and `adamw_torch_fused`; logs showed `grad_norm=nan` and unchanged LoRA parameters. | Defaults overrode the intended precision. The final run explicitly disabled fp16/bf16/checkpointing and used ordinary AdamW. The failed attempt was not counted as a pass. |
| `152828` | Slurm `FAILED 1:0` after 0 seconds; no SFT log was created. | The new output directory `b` was mistakenly used as the cache root while the export remained at `a/cache/train`. The fix writes output to `b` and reads input from `a/cache/train`. |
| `152927` | The corrected path and configuration completed two training steps and receipt validation. | Scoped workflow passed; other configurations remain unverified. |

## Evidence

Raw logs and receipts are archived outside the repository at:

`/Users/xinshen/Desktop/master2/清华/jittor/artifacts/cuda-adaptation-board/evidence/CUDA-19/attempt-152927/`

`validation-summary.json` is the concise acceptance summary. `public-sft-receipt.json` records installed source identity, steps, gradient norms, and per-step parameter hashes. `cached-dataset-receipt.json` records the real cache path and tokenized row hashes. `args.json` records effective arguments. `sft.log` and `slurm.out` are raw output. SHA256 values are recorded in `support/accepted-configurations.json` under `examples/train/cached_dataset.evidence`.

## Scope limits

This record does not cover other models, larger datasets, FP16/BF16, fused optimizers, checkpoint save/restore, evaluation, distributed training, or the other official cached-dataset scripts. The generic CUDA status in `support/scope.json` is unchanged. A broad hardware-support claim still requires the repository's official-test nodes, per-node placement traces, and independent PyTorch comparison.
