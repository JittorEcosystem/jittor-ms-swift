# Replay the official training plugin recipes

[中文](README.md)

Use an allocation with one RTX 4090. Check out the Swift and Jittor bases named in the receipt for each example and apply its `swift.patch` and `jittor.patch`. Set `MODEL_DIR` to the official model snapshot. For Phi-4, set `DATASET_DIR` to the official LaTeX OCR snapshot. The runner checks the original script, source diffs and asset hashes.

```bash
bash tools/task_train_plugins/run.sh loss-scale native
bash tools/task_train_plugins/run.sh loss-scale jittor
bash tools/task_train_plugins/run.sh phi4-tuner native
bash tools/task_train_plugins/run.sh phi4-tuner jittor
```

For each invocation, use the independent Python environment named in the receipt and choose a new absolute `RESULT_DIR` outside the checkout. Set `SWIFT_SOURCE` and `MODEL_DIR`. Set `JITTOR_COMPAT_SOURCE` for Jittor, and set `JITTOR_FLASH_ATTN_JITTOR_SRC` to the official FlashAttention source with the CUTLASS submodule initialized for the Phi-4 Jittor run.

To continue from a verified training checkpoint, set `RESUME_CHECKPOINT` to the absolute checkpoint directory. The Phi-4 Slurm continuation used one GPU and 120 GiB of allocated host memory. Assets and unpacked checkpoints on tmpfs count toward that allocation.

The runner calls the pinned upstream example and saves its logs, exit code and checkpoints. The full recipes use the default FlashAttention settings. For Phi-4, the paired fixed-input and controlled resume runs use `FLASH_ATTENTION_DETERMINISTIC=1`. With the default setting, 28 AdamW update tensors exceeded the same tolerance across two native PyTorch runs.
