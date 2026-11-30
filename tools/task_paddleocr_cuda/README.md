# PaddleOCR-VL-1.6 CUDA reproduction

Run the pinned `examples/models/paddle_ocr/train.sh` on one RTX 4090 with its original BF16 LoRA, FlashAttention 2, padding-free batches and four DataLoader workers. The script uses the ModelScope LaTeX OCR handwriting subset and runs 125 updates.

Use separate native PyTorch and Jittor Python environments. Both require Transformers 5.2.0, PEFT 0.18.1 and MS-Swift at the pinned revision. Use PyTorch 2.11.0+cu130 and FlashAttention 2.8.3 for the native run. The Jittor launcher verifies the installed `jittor` and `jittor-compat` source revisions and stages their files with the shared runtime preparation tool. It applies the task patch to the staged copy and uses the pinned official FlashAttention source with CUTLASS.

Set `SWIFT_SOURCE`, `PADDLE_MODEL_DIR` and `CUDA_VISIBLE_DEVICES` for the pinned Swift checkout, the verified PaddleOCR-VL-1.6 snapshot and the allocated GPU. Make the original ModelScope dataset available to both environments. On the Jittor side, set `CUDA_HOME` for CUDA 13, `PADDLE_CUDA_RUNTIME_LIB` for the runtime library directory and `JITTOR_FLASH_ATTN_JITTOR_SRC` for the official FlashAttention source checkout.

```bash
PADDLE_PYTHON="$NATIVE_PYTHON" PADDLE_OUTPUT="$RESULTS/native" ./run.sh native
PADDLE_PYTHON="$JITTOR_PYTHON" PADDLE_OUTPUT="$RESULTS/jittor" ./run.sh jittor
python compare.py "$NATIVE_TRAINER_STATE" "$JITTOR_TRAINER_STATE"
```

Use new absolute output directories outside the checkout. The launcher records environment details, training output and one-second GPU samples. The trainer state is in the final checkpoint below each output directory. The Jittor runtime receipt records the device, zero-fallback check and the difference between the initial and final adapter parameters. The four Jittor workers fetch raw rows while the training thread runs the original encoder and collator.
