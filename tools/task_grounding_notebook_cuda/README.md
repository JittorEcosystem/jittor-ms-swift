# Qwen2.5-VL grounding Notebook CUDA inference

Use the pinned Swift checkout at `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` and its original `examples/notebook/qwen2_5-vl-grounding/zh.ipynb`. In a temporary Swift source tree, apply only `swift/tuners/base.py` from the [recorded adapter-loader patch](https://github.com/King-Wood-Shen/ms-swift/commit/906b807504666109e97440a990e1e99e78bd910f).

The acceptance environments used Transformers 4.56.2, PEFT 0.17.1, datasets 3.6.0, qwen-vl-utils 0.0.14 and PyAV. The native CUDA reference used PyTorch 2.11.0+cu130 and TorchVision 0.26.0+cu130. The candidate used the recorded Jittor 2.0.2 wheel with its task-local Torch compatibility, TorchVision overlay and CUDA 13.0.88. Set `backend_fallback=error` for the candidate and enable the Jittor Torch shim before invoking Python.

Choose a fresh scratch directory for each acceptance run. Point `HF_HOME` and `MODELSCOPE_CACHE` at that scratch volume. The model and COCO source shards use tens of gigabytes. The recorded allocation had 220 GiB of host RAM. Set `GROUNDING_SWIFT_SOURCE` to the patched Swift source root and choose one RTX 4090 via `CUDA_VISIBLE_DEVICES`. If the dependencies or candidate TorchVision overlay live outside the Python environment, supply them via `GROUNDING_DEPS` and `GROUNDING_TORCHVISION_OVERLAY`, respectively.

```sh
python tools/task_grounding_notebook_cuda/run_inference.py \
  "$SWIFT_ROOT/examples/notebook/qwen2_5-vl-grounding/zh.ipynb" \
  "$OUTPUT" jittor
```

For the reference, invoke the same script with `native` in the independent PyTorch CUDA environment. Each successful run produces 20 PNGs and a `receipt.json` with generated responses and parsed boxes.

[Recorded results](../../docs/cuda-evidence/grounding-notebook-cuda.en.md)

## Train and reload the resulting checkpoint

The training entrypoint extracts the original SFT command from `zh.ipynb`. The recorded run used Jittor source `50aeb8624a18d48a659603ea9cf16c9243ee02fa`, Swift runtime `4dabd90cc9d2409e562c656a2cffb93729e1c0de`, Transformers 4.56.2, and CUDA 12.2. Set `JT_SAVE_MEM=1`, `device_mem_limit=18253611008`, `cpu_mem_limit=51539607552`, and `auto_flush_ops=0`. The training runner uses one preprocessing process and loads batches in the trainer process.

```sh
python tools/task_grounding_notebook_cuda/train.py \
  "$SWIFT_ROOT/examples/notebook/qwen2_5-vl-grounding/zh.ipynb" "$TRAIN_OUT"
```

Take `FINAL_CHECKPOINT` from the training completion line. Start a fresh process in the inference environment described above, and supply that path as the fourth argument.

```sh
python tools/task_grounding_notebook_cuda/run_inference.py \
  "$SWIFT_ROOT/examples/notebook/qwen2_5-vl-grounding/zh.ipynb" \
  "$OUTPUT" jittor "$FINAL_CHECKPOINT"
```

[Training and checkpoint reload evidence](../../docs/cuda-evidence/grounding-notebook-training-cuda.en.md)
