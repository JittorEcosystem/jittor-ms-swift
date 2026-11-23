# Agent demo: selected CUDA functional result

This record covers the fixed [official `demo_agent.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_agent.py) `infer` and `infer_stream` branches with a local copy of Qwen2.5-1.5B-Instruct in BF16. The example source was unchanged except for resolving the model path. A task-local Python wrapper executed the pinned script with `runpy`, checked Jittor model parameters on CUDA, BF16, and zero fallback before and after the example. The wrapper is distinct from a bare `python examples/infer/demo_agent.py` command.

## infer

Slurm Step `198452.batch`: one allocated and used NVIDIA GPU, `COMPLETED 0:0`. The original non-streaming branch produced two structured `get_current_weather` calls with `location=Beijing`. The tool returned `32`, `Sunny`, and `50` values, after which the model produced a follow-up answer. Public workflow and semantic assertions passed; the script and enclosing runner exited zero, with fallback count zero.

## infer_stream

The same Step executed the original streaming branch. Its two structured weather calls, tool replies, subsequent generation, and stream completion passed the same functional assertions. This is the second branch of **one** selected official entrypoint and one model configuration, not another configuration pass.

## Source and limits

The tested Jittor transpose compatibility fix was delivered on the [personal CUDA branch](https://github.com/King-Wood-Shen/jittor/commit/8a2ab2b90119244fa0893f7c1326933238f6881d); official Swift source is fixed at `ff512877`. This is a selected CUDA functional pass, not a claim that the repository default integrated runtime or every Agent model passes. Inference training and recovery do not apply; synchronized public performance was not measured.

An additional independent numeric diagnostic failed at token 56 (relative L2 `0.112485879` against `0.10`) and token 57 (argmax change); its failed Step `198471.batch`, plus a later failed diagnostic, remain failures. They are not presented as a numerical parity pass or as an upstream test pass. Earlier FP32 local evidence remains a separate configuration.
