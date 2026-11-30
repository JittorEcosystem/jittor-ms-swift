# Agent serving on one CUDA GPU

The runner uses the pinned MS-Swift Agent deployment example at
`ff5128777dd3dc5538f1a95fbcc29442c327d7d2` and a local snapshot of the
official `Qwen/Qwen2.5-7B-Instruct` model. It binds the HTTP server to
loopback and writes evidence outside the checkout.

Run the native baseline in an environment with PyTorch, CUDA vLLM,
OpenAI's Python client, and the pinned Swift dependencies. Then run the
candidate in the Jittor CUDA environment with the experimental vLLM
worker and runtime guard installed.

```bash
tools/task_agent_deploy_cuda/run.sh native "$SWIFT_SOURCE" "$MODEL_PATH" "$RESULTS/native"
tools/task_agent_deploy_cuda/run.sh jittor "$SWIFT_SOURCE" "$MODEL_PATH" "$RESULTS/jittor"
python tools/task_agent_deploy_cuda/compare.py "$RESULTS/native/roundtrip.json" "$RESULTS/jittor/roundtrip.json"
```

Set `CUDA_VISIBLE_DEVICES` to a single assigned GPU before launching.
You can pass a fifth argument to change the local HTTP port. The
candidate enables eager execution with Triton attention and a fixed
KV-cache budget. The official model, Hermes template, and context
limit come from the pinned server script.

Both runs check model discovery and two-request tool round trips in
ordinary and streaming mode. The candidate also records GPU worker
identity, Jittor parameter placement, and fallback counters for each
request. Evidence includes the API responses, runtime versions, GPU
samples and, for the candidate, per-request worker records.
