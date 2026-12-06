# MiniCPM-V-4.6 single-GPU CUDA reproduction

Run the pinned MS-Swift MiniCPM-V example on one allocated RTX 4090. The entry point uses the official BF16 LoRA recipe and handwritten LaTeX OCR subset. Each run completes one epoch with training and evaluation batch sizes of one, 16 accumulation steps, a 2,048-token limit and four DataLoader workers.

- Set `SWIFT_SOURCE` to a clean MS-Swift checkout at `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`.
- Set `MINI_MODEL_DIR` to the `OpenBMB/MiniCPM-V-4.6` snapshot. The runner verifies the model and configuration hashes in `model.sha256`. Set `MODELSCOPE_CACHE` to the cache for `AI-ModelScope/LaTeX_OCR:human_handwrite#20000`.
- For each run, set `MINI_PYTHON` to the selected Python executable and `MINI_OUTPUT` to a new absolute results directory outside the checkout. Use Transformers 5.7.0, PEFT 0.18.1, tokenizers 0.22.2 and huggingface-hub 1.5.0. Use PyTorch 2.11.0+cu130 and TorchVision 0.26.0+cu130 in the native environment.
- For Jittor, install the pinned Jittor and jittor-compat builds checked by [stage_runtime.py](../task_qwen3_vl_cuda/stage_runtime.py). Set `CUDA_HOME` to the CUDA 13 toolkit, `MINI_CUDA_RUNTIME_LIB` to the CUDA runtime library directory and `JITTOR_FLASH_ATTN_JITTOR_SRC` to the pinned FlashAttention checkout with its CUTLASS submodule. The runner checks both Git revisions and stages the compatibility source in a temporary directory.

```bash
MINI_PYTHON="$NATIVE_PYTHON" MINI_OUTPUT="$NATIVE_RESULT" tools/task_minicpmv_cuda/run.sh native
MINI_PYTHON="$JITTOR_PYTHON" MINI_OUTPUT="$JITTOR_RESULT" tools/task_minicpmv_cuda/run.sh jittor
python tools/task_minicpmv_cuda/compare.py "$NATIVE_RESULT/trainer_state.json" \
  "$JITTOR_RESULT/trainer_state.json" "$JITTOR_RESULT/training-runtime.json"
```

The Jittor run uses the CUDA 13 wheel runtime and synchronous CUDA launches. Its depthwise convolution with 6,144 channels and kernel size four uses CUDA slices and FP32 accumulation, with BF16 output under autocast. To resume, set `MINI_RESUME_CHECKPOINT` to an absolute checkpoint path containing the optimizer, scheduler, and RNG state. Four workers read raw examples and the training thread performs tokenization and tensor collation. The CUDA TorchVision shim applies antialiased bicubic resizing to unsigned 8-bit tensors. Keep checkpoints and raw logs in the output directories.

[Official MiniCPM-V example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/minicpmv/train.sh) · [中文说明](README.zh.md)
