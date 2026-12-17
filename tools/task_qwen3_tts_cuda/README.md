# Qwen3-TTS on two RTX 4090s

[中文](README.zh.md)

This runner uses the official `prepare_data.py`, `train.sh` and `infer.py` from Swift commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. It retains the original 1.7B Base model, full BF16 fine-tuning, two training ranks, per-device batch size 4, maximum length 4096, one epoch and `speaker_test`. The epoch has 103 optimizer updates.

The native Python environment needs PyTorch 2.11.0 for CUDA 13, torchaudio 2.11.0, Transformers 4.57.3, Accelerate 1.12.0, `qwen-tts==0.1.1` and the dependencies of the pinned Swift checkout. The Jittor environment uses the same Swift dependencies and a working TensorBoardX writer. Pass any extra candidate dependency directories as a colon-separated `TTS_JITTOR_DEPS`.

Use fresh result directories within a two-GPU allocation. Set `CUDA_VISIBLE_DEVICES` to the two assigned devices.

```bash
export TTS_SWIFT_SOURCE=/path/to/pinned-swift
export TTS_NATIVE_PYTHON=/path/to/native/bin/python
TTS_OUTPUT=/path/to/results/native bash run.sh native

export CUDA_HOME=/path/to/cuda-13-toolkit
export TTS_JITTOR_PYTHON=/path/to/candidate/bin/python
export TTS_CANDIDATE_SITE=/path/to/fingerprinted/jittor-site
export TTS_NATIVE_PARQUET=/path/to/results/native/tts_data.parquet
TTS_OUTPUT=/path/to/results/jittor bash run.sh jittor
```

`stage_compat.py` verifies source fingerprints, copies the runtime and applies the patch only to the copy. The Jittor run uses native Torchrun to launch ranks and a separate TCP port for the Jittor NCCL rendezvous. It runs data loading without thread prefetch and retains the training batches and data. When reusing Parquet across allocations, the runner relocates both audio path columns. Set `TTS_ORIGINAL_MODELSCOPE_CACHE` if the original run used a custom cache directory.

Gradient clipping reduces blocks on the GPU. AdamW moments reside in host memory between steps and return to the GPU per parameter for updates. Synthesis loads each backend's own `checkpoint-103`. For the codec parity check, set `torch.backends.cudnn.allow_tf32 = False` in both processes before the official preprocessing script and set `jt.flags.float32_cudnn_precision = "highest"` for Jittor. Join examples by the audio and message keys.
