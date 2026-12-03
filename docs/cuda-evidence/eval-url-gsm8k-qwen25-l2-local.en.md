# Online GSM8K evaluation on CUDA

Two fixed public GSM8K prompts tested Qwen2.5-0.5B-Instruct BF16 on independent native PyTorch and the task-local Jittor runtime. The token IDs, attention masks and weights matched. All logits and argmax positions matched exactly, with zero backend fallback.

Slurm Step `197388.0` ran the pinned `eval.sh` through OpenCompass. The client and runner exited successfully. The service handled all 100 GSM8K requests and reported 42.0% accuracy with zero server fallback. Numerical parity covers the two-prompt comparison. The companion evidence page records the [full official ARC run](eval-url-arc-234026.en.md).

[中文证据](eval-url-gsm8k-qwen25-l2-local.md)
