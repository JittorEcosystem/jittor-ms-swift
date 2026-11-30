# Agent inference CUDA validation

The default entrypoint of `demo_agent.py` at `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` passed on one RTX 4090. The run used `TransformersEngine`, the original Qwen2.5-1.5B-Instruct BF16 weights, `max_batch_size=64`, a 512-token generation limit per turn, and temperature 0. The runner retained Slurm's single-GPU mapping, loaded the same model from local snapshot `3c3787b7c81927cc64ad45dc32ff1c9ce2a5de34`, and explicitly selected its `qwen2` model type and `qwen2_5` template. [Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_agent.py)

## infer

Jittor completed non-streaming inference in `214893.batch`. It emitted `get_current_weather(location="Beijing")`, received the demo tool result, and answered with sunny conditions, 32 degrees, and 50% humidity. PyTorch passed the same functional assertions in `214666.batch`.

## infer_stream

The same Jittor Step completed streaming tool calling, tool result handling, and the follow-up answer. The two branches produced two structured calls with zero CUDA fallback. Slurm recorded `COMPLETED 0:0`.

## Numerical comparison

The independent native reference is PyTorch 2.11.0+cu130 from `214669.batch`. Both backends used identical 211-token inputs and produced full logits of shape `[1, 211, 151936]`. The maximum per-token relative L2 was **0.015871**, below the 0.10 limit. The median was zero, argmax agreed at all 211 positions, and mean NLL increased by 0.036%.

The Jittor changes aligned FlashAttention compilation flags and the FP32 reduction order in BF16 RMSNorm. The first-layer residual fixture went from 13 normalization differences to zero. The additional replay with hidden-state collection produced different logits, so numerical acceptance uses the saved default-forward logits. [Jittor fix commit](https://github.com/King-Wood-Shen/jittor/commit/8454726551345e04b6bab7c8dd6e7132636cc158) · [PyTorch CUDA mean source](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/ReduceMomentKernel.cu) · [PyTorch FlashAttention build settings](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/CMakeLists.txt)

The evidence covers the script's default TransformersEngine path. It excludes vLLM, LMDeploy, the commented continuation function, and performance measurements. [Validation data](agent-demo-bf16-parity.json) · [Historical functional and numerical results](agent-demo-official-default-bf16.md) · [Earlier FP32 result](agent-demo-qwen25-local.md)
