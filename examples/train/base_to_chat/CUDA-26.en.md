# CUDA-26: Qwen2 Base conversational LoRA SFT

[简体中文](CUDA-26.md)

This record covers one CUDA configuration for `examples/train/base_to_chat`: Qwen2-0.5B Base with public Swift 4.5.2 and LoRA (rank 8, alpha 32), one update on three training conversations, and generated evaluation on one held-out conversation. The model and four-row fixture came from local cache and an approved historical input; the fixture SHA256 is `f38c7295…fec5a65af`.

Job `153785` ran on an RTX 4090 (SM89), using Jittor/compat source `f82913e38fbf0487e64a898449a75e1021e520c4` and Swift upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. Training produced finite loss `4.05692768`, completed one optimizer step, and changed all 336 trainable LoRA tensors. The labels reaching the actual loss path included both supervised tokens (4) and `-100` masking (1).

Held-out sample `5b11ea2384e142c0` had reference “你好。” and generated “Hello is a greeting that is used to”; ROUGE-L and BLEU-4 were both 0. Raw `model.generate` token IDs are recorded separately from Swift's serialized-text metric tokens. The complete run, checkpoint, and receipts remain at remote `tasks/CUDA-26/runs/base-chat-generate-153785/`, with `validation-summary.json` as the validation anchor.

This is integration evidence for one local Qwen2 Base configuration, one update, and four short conversations. It does not establish training quality, performance, support for all Base models, OCR, or Qwen2.5-VL. Slurm marked the job FAILED because the task script assumed a non-versioned Swift output path; the completed training and generation artifacts passed when checked with the corrected validator. Training was not repeated.
