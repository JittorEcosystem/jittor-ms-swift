# CUDA LoRA-GA: Gradient-Estimated Initialization and Three SFT Updates

This directory validates the pinned public `swift sft --init_weights lora-ga` route. The approved four-row Qwen2-0.5B Base JSONL supplies two batches for gradient estimation, followed by exactly three SFT updates. The task-isolated install preserves the upstream algorithm; it does not replace gradient or factorization mathematics.

The authorized CUDA-32 configuration and remote paths are in `validation-manifest.json`. On a Slurm compute node, `cuda32_preflight.sbatch` performs task-local VCS installation, a real CUDA tensor/JIT warm-up, and public Swift argument collection. After it succeeds, run `cuda32_train_reload.sbatch`. Release the first cold-build permit once `loraga-audit.partial.json` records `first_optimizer_step_completed`. After training exits, the script starts a fresh Python process and reloads the converted adapter through public `swift infer`.

The probe observes public estimator outputs, gradients passed to each linear layer, initialized factors/base-weight deltas, and per-step training gradients and parameter updates. The algorithm calls continue to execute the original functions from the pinned `lora_ga` SHA.
