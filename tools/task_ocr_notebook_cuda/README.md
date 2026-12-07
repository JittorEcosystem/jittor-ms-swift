# Qwen2-VL OCR Notebook CUDA training and inference

Use Swift commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` and the two original notebooks under `examples/notebook/qwen2vl-ocr`. The runners execute the pinned cells headlessly and record training and inference completion. They expect a single visible RTX 4090, a Jittor Torch CUDA runtime configured with `backend_fallback=error`, and a writable output directory. Put ModelScope, Hugging Face, and Jittor caches on node-local storage.

The acceptance used Jittor 2.0.2 with compatibility support, CUDA 13.0.88, Transformers 4.56.2, PEFT 0.17.1, datasets 3.6.0, qwen-vl-utils 0.0.14, the candidate TorchVision overlay and PyAV. Enable the Jittor Torch shim before importing Torch. The Swift source for inference includes only the change to `swift/tuners/base.py` from the [adapter-loader patch](https://github.com/King-Wood-Shen/ms-swift/commit/906b807504666109e97440a990e1e99e78bd910f).

```sh
nb="$SWIFT_ROOT/examples/notebook/qwen2vl-ocr"
python tools/task_ocr_notebook_cuda/train.py "$nb/ocr-sft.ipynb" "$TRAIN_OUT"
python tools/task_ocr_notebook_cuda/infer.py "$nb/infer.ipynb" "$FINAL_CHECKPOINT" "$INFER_OUT"
python tools/task_ocr_notebook_cuda/audit.py "$FINAL_CHECKPOINT" "$INFER_OUT"
```

Take `FINAL_CHECKPOINT` from the training completion line. To recover an interrupted run, set `OCR_RESUME` to a complete checkpoint directory and retain `TRAIN_OUT`. The runner applies the Transformers 4.56.2 batch-cursor adjustment on resume. The inference stage creates ten PNGs and `receipt.json` with predicted and reference LaTeX.

[Recorded CUDA evidence](../../docs/cuda-evidence/ocr-notebook-cuda.en.md)
