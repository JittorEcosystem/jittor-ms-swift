# Qwen3-8B activation CPU offload on CUDA

[中文版](activation-cpu-offload-qwen3-8b.md)

The selected configuration uses the activation CPU offload training script and FSDP2 configuration from Swift revision `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. Two RTX 4090 GPUs ran the original Qwen3-8B model with BF16, LoRA rank 8, the Chinese Alpaca dataset, a maximum length of 4096, and 16 gradient-accumulation microbatches. The run was bounded to the first optimizer update and saved a checkpoint at that step.

Both runtimes used Transformers 4.56.2, Accelerate 1.10.1, and PEFT 0.17.1. The independent reference used PyTorch 2.11.0.

| Runtime | Step ID | First-step loss | Result |
| --- | --- | ---: | --- |
| Independent native PyTorch CUDA | `217107.0` | 2.244377613 | Update and save passed |
| Jittor CUDA candidate | `223991.0` | 2.246849060 | Update passed, shard files written |

The Jittor job took 31 minutes and 46 seconds. Each rank completed 16 microbatches and recorded 10,624 activation offloads and reloads. Transfer sizes matched in both directions at 9,191,530,480 bytes on rank 0 and 9,815,794,904 bytes on rank 1. Peak allocated device memory was approximately 18.68 GiB and 18.71 GiB, respectively. The relative loss difference was approximately 0.11%. The run required zero backend fallbacks on both ranks.

The core candidate commit is `1d4f2905e9d8f4822a0813b08f212acae36feb8b`. The run used task-local CPU residency for frozen weight shards and independent CPU PyTorch DCP processes to write model and optimizer shards. The first dual-GPU update passed. Follow-up step `226086.0` verified model shard readback and found an optimizer shard mismatch. The follow-up two-step run is recorded below.

## Two updates and sharded checkpoint readback

Jittor step `226607.0` completed two updates and 32 microbatches. Both checkpoints passed tensor-by-tensor readback for model and optimizer state. Each rank read back 504 model tensors, 1,008 optimizer moment tensors, and 504 optimizer step tensors per save. The job took 35 minutes and 5 seconds.

| Step ID | First-step loss | Second-step loss |
| --- | ---: | ---: |
| PyTorch `226087.0` | 2.244377613 | 2.027940273 |
| Jittor `226607.0` | 2.247893333 | 2.170743227 |

The second-step loss differed by approximately 7.04%, exceeding the 1% tolerance. An isolated sampler test found that all of the first 64 positions differed with the same seed. The batch-aligned replay is recorded below.

## Batch-aligned PyTorch comparison

Swift's `BatchSamplerShard` generated different index orders from the same seed in the two runtimes. The comparison replayed the original PyTorch index order while preserving the dataset, rank partitioning, and training arguments. Input IDs, labels, and attention-mask fingerprints matched for all 64 rank-local microbatches.

| Runtime | First-step loss | Second-step loss |
| --- | ---: | ---: |
| PyTorch `226861.0` | 2.244377613 | 2.027940273 |
| Jittor `227261.0` | 2.246729851 | 2.027575016 |

The relative errors were 0.105% and 0.018%, within the 1% tolerance. Jittor completed two updates, exact checkpoint readbacks, and zero-backend-fallback checks on both ranks in 34 minutes and 48 seconds. Each rank recorded 21,248 activation offloads and reloads. The recorded byte counts matched in both directions at 20,248,310,600 on rank 0 and 16,053,021,244 on rank 1. The sampled LoRA weights changed in both runtimes at the second optimizer update, when the learning rate became nonzero.

## Fresh-process resume

Step `227393.0` saved `checkpoint-1` with the same two-step training schedule and stopped the training process. A new process used Swift's resume entrypoint to reconstruct the PEFT model and restore model and optimizer shards on both ranks. It completed 16 microbatches and the second optimizer update. The new model and optimizer checkpoints passed exact tensor readback. Slurm exited successfully after 34 minutes and 17 seconds.

The resumed second-step loss was 2.169579983, compared with 2.170743227 for uninterrupted Jittor step `226607.0` using the same Jittor sample order. The relative difference was approximately 0.054%. Gradient norms were 2.542083 and 2.520770, respectively, and the learning-rate schedules matched. The CPU core gate passed 330 tests.

This configuration used independent CPU PyTorch DCP processes to write and read DCP files and exported the PEFT adapter used by Swift's resume entrypoint from the model shards. The evidence covers the selected two-step configuration. Full-epoch training, performance acceptance, and the repository's default pins are outside this scope.

[Core patch and regression tests](https://github.com/King-Wood-Shen/jittor/commit/f9f543e78bd135b73ce2a4d032cc1c7bfacba1a7)

[Pinned official training script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/activation_cpu_offload/train.sh)
