# CUDA-23: Fine-tuning with new special tokens

## Scope

The pinned `jittor-ms-swift` repository completed two LoRA SFT steps through the public Swift CLI on one NVIDIA GPU. A fresh Python process then loaded the saved checkpoint and exercised the added token, CUDA logits, and bounded generation. This is evidence for this configuration only; it does not accept every model, precision, training length, or device.

## Pinned software and hardware

| Item | Value |
|---|---|
| Integration repository | `JittorEcosystem/jittor-ms-swift@08f2f16bd9859d438d79567e0bf51ecc20c76251` |
| Integration distribution | `jittor-ms-swift 2.0.0.dev1` |
| Upstream Swift | `modelscope/ms-swift@ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, `ms-swift 4.5.2` |
| Jittor and compat | `jittor 2.0.2` / `jittor-compat 2.0.2`, both from `0a23c2410cf3571e15200466b4caf4019f90d8cf` |
| Model | `Qwen/Qwen2-0.5B`; cached weight SHA-256 `9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad` |
| Python / CUDA | CPython 3.11; CUDA 12.2.140; driver 580.178.04; g++ 11.5.0; SM 89 |
| GPU | NVIDIA GeForce RTX 4090, node `cscg-qh04`. Training allocation UUID `GPU-d813000b-1bfa-885e-cd61-0de97b365732`; reload allocation UUID `GPU-bc6be0a8-1baf-e4b1-738f-316f3e6754e9` |

## Execution and results

The [CUDA SFT job](../../tools/training/cuda23_special_tokens.sbatch) uses [run_swift_cli_cuda.py](../../tools/training/run_swift_cli_cuda.py) to invoke the public `swift sft` CLI. Key arguments:

```text
--model Qwen/Qwen2-0.5B
--tuner_type lora
--new_special_tokens <100-token file>
--torch_dtype float32 --fp16 false
--num_train_epochs 1 --max_steps 2 --per_device_train_batch_size 1
--learning_rate 1e-4 --lora_rank 8 --lora_alpha 16
--target_modules all-linear --modules_to_save embed_tokens lm_head
--gradient_accumulation_steps 1 --gradient_checkpointing false
--save_strategy steps --save_steps 1 --max_length 128 --attn_impl eager
```

The fixed dataset contains three examples (JSONL SHA-256 `a7035b7198db40d8c850395dd5501e47af34a79e25ed2843a3f0828d460f9afa`). The official 100-token file has SHA-256 `067db7ab5cc95193c0c37391b7335b912bbc122b3b31a8cf14a4d17f78ccf082`.

| Optimizer step | Loss | Grad norm | Token accuracy |
|---:|---:|---:|---:|
| 1 | 4.60218334 | 49.26383972 | 0.25 |
| 2 | 3.54490781 | 70.36708069 | 0.38461538 |

An initial run loaded float32 weights while Swift's default `fp16=True` remained enabled. Both steps then had NaN gradient norms and none of the 338 adapter tensors changed. Explicit `--fp16 false` made the gradients finite and the saved added-token embedding row changed. This precision setting is required for this reproduced command.

## Token and checkpoint evidence

- The base tokenizer has 151646 entries; adding the 100 official special tokens yields length 151746.
- `<|99|>` receives new token ID **151745**.
- `embed_tokens` and `lm_head` have shape `[151936, 896]`; both cover the token ID and its embedding row is finite.
- All 896 scalars in the `embed_tokens` row changed from checkpoint-1 to checkpoint-2. Its SHA-256 changed from `1adf3a138d6591935449a64386eaf41fd8bce9ac50ae3376e541a0f2b6d28be2` to `071c70a28fa3f4785c2e621c5e0a02659506eb9d26769e0e228de9f2312d430a`.
- A fresh process loaded checkpoint-2; its tokenizer encoded the probe input with ID 151745, and the input embedding has 151936 rows.
- CUDA logits had shape `[1, 5, 151936]`, all values were finite, and greedy generation returned 8 tokens.
- The runtime report records `probe_device=device` and fallback count 0 before and after execution.

## Reproducible artifacts

Server task root: `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-23`.

- SFT job `152671`: `output/152671/runtime-sft.json`, `train/v0-20261104-004738/logging.jsonl`, and `checkpoint-1/2`.
- Embedding audit: `output/152671/embedding-audit.json`.
- Reload job `152780`: `source-audit/CUDA-23/downstream/slurm-152780.out`.
- Reload reports: `output/152671/reload-audit.json` and `runtime-reload.json`.
- No Jittor core or shared environment was modified, and no push or PR was made.
