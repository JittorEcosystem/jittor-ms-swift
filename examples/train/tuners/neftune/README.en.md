# NEFTune CUDA Three-Step Public Training Acceptance

CUDA-16 checks one approved representative configuration of the official NEFTune training path: Qwen2-0.5B, FP32, LoRA rank 8, alpha 5, fixed seed 2026, and three optimizer steps. It uses the existing cached model and performs no model download.

`neftune_acceptance.py` calls the public Swift SFT argument path through ms-swift 4.5.2 `swift.pipelines.sft_main(argv)`, matching the `swift sft` / `--neftune_noise_alpha` form in the pinned official `examples/train/tuners/neftune/train.sh`. A process-local observer wraps the Transformers 4.56.2 NEFTune hook: the candidate calls the official hook unchanged and records its actual noise; native Torch independently exercises its hook, then replays the candidate's recorded per-step noise for a three-step numerical comparison of every trainable gradient, parameter, and AdamW state from the same inputs and LoRA initialization. The observer does not change the loss, optimizer, model implementation, or persistent source.

Submit `run_cuda16.sbatch` for one single-GPU Slurm job. It calls `artifacts/cuda-adaptation-board/evidence/CUDA-16/run.sh` to run candidate and oracle serially, then the comparator. Resource and first-JIT gates must be granted first. Job evidence is stored under board `evidence/CUDA-16` and remote `tasks/CUDA-16/output/<job-id>`.

Any result applies only to this model, precision, single-GPU public SFT path, and three-step configuration. It does not establish resume, other precisions, model families, or multi-GPU coverage.
