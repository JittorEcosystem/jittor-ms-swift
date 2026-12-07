# Qwen3-TTS validation on two RTX 4090s

[中文](qwen3-tts-official-cuda.md) · [Reproduction](../../tools/task_qwen3_tts_cuda/README.md)

The official Qwen3-TTS example at Swift commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` uses `Qwen/Qwen3-TTS-12Hz-1.7B-Base`. The training recipe uses full BF16 fine-tuning, two ranks, a per-device batch size of 4, gradient accumulation of 1, maximum length 4096 and one epoch. Both training runs used the same 832 examples prepared by the native pipeline. Synthesis uses `speaker_test` and the official example text.

## Audio encoding

Step `244330.0` ran the official `prepare_data.py` with native PyTorch and Jittor on the same RTX 4090 with cuDNN TF32 disabled. **832 of 832** examples had the same code shape, **757 of 832** complete sequences matched, and **1,078,929 of 1,079,328 tokens** matched (99.963%). In the eight-example layer comparison in Step `244306.0`, disabling TF32 reduced encoder output relative L2 error to about `1.46e-5`, and all 9,536 codec tokens matched.

[Official audio preparation script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/prepare_data.py)

## Full fine-tuning

| Runtime | Slurm Step | Optimizer updates | Final evaluation loss | Final evaluation token accuracy | Highest sampled GPU memory |
|---|---|---:|---:|---:|---:|
| Native PyTorch 2.11.0+cu130 | `244071.0` | 103/103 | 2.41650510 | 69.2810% | 20,008 MiB |
| Jittor CUDA 2.0.2 | `244957.0` | 103/103 | 2.42968750 | 68.4641% | 21,629 MiB |

The candidate uses a separate TCP rendezvous for Jittor NCCL, disables threaded loader prefetch and relocates both audio path fields when reusing Parquet across allocations. Gradient clipping reduces blocks on the GPU. Both AdamW moment buffers reside in host memory between updates and return to the GPU per parameter for the update. STFT runs in FP32 with the BF16 Transformer training configuration retained. Step `244869.0` compared three AdamW updates and measured about 0.33% BF16 parameter relative L2 error.

Earlier, Step `244169.0` hit an approximately 1 GiB gradient-clipping allocation, and `244202.0` passed the first optimizer step before running out of GPU memory in SDPA backward on the second update. Step `244850.0` completed two updates and checkpointing with optimizer moments moved between CPU and GPU.

[Official training script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/train.sh)

## Checkpoint synthesis

Native Step `244071.0` synthesized a 24 kHz WAV with 238,080 samples (9.92 seconds) from its own `checkpoint-103`. Jittor Step `244957.0` synthesized a **216,960-sample, 24 kHz, 9.04-second** WAV from its own `checkpoint-103`. The samples were finite and the waveform was non-silent. Its SHA-256 was `5e3350cf0d22ebe08aa9f59c62e196f647efafe248dc3151f4ea7670d6bc96fc`. The job exited successfully after 44 minutes and 17 seconds.

[Official synthesis script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/infer.py)
