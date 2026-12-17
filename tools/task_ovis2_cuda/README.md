# Ovis2 CUDA validation tools

Use the official `examples/models/ovis2/train.sh` at Swift revision `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, Transformers 4.51.3, and a checkpoint matching `model.sha256`. The [validation report](../../docs/cuda-evidence/ovis2-official-cuda.md) records the tested configuration.

Load `siglip_compat.py` before Swift loads the checkpoint in either backend. It preserves the snapshot's chat template with Transformers 4.51. The Jittor run also loads `fx_pytree_compat.py` before importing Swift and `model_compat.py` before model loading. Set `OVIS_FX_PYTREE_SOURCE` to the installed independent PyTorch source file `torch/fx/_pytree.py`. Use the complete FlashAttention Python package for the Rotary imports and the Jittor CUDA FlashAttention integration for the model kernels.

Use the CUDA placement, LoRA delta, and backend fallback audit from [MiniCPM-V](../task_minicpmv_cuda/acceptance.py) for the Jittor training process. Compare the final receipts after both runs.

```bash
python tools/task_ovis2_cuda/compare.py native/trainer_state.json jittor/trainer_state.json jittor/runtime.json
```
