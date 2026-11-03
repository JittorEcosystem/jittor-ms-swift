# LoRA Serving

This example loads a named LoRA through ms-swift's public deployment entry point and serves an OpenAI-compatible HTTP API. It selects Swift's Transformers backend to exercise the Jittor CUDA path. External engines such as vLLM bypass the Jittor shim and cannot substantiate a Jittor serving result.

The caller supplies the model and adapter; the example does not copy or download either asset. Set `CUDA20_MODEL_PATH`, `CUDA20_ADAPTER_NAME`, and `CUDA20_ADAPTER_PATH`, then run `server.sh`. The default listener is local-only at `127.0.0.1:18020`. `client.py` uses Swift's official `InferClient` to send a real request to `/v1/chat/completions`.

The server uses `python3` by default. Set `CUDA20_PYTHON` to select the Python environment with the Jittor shim installed.

`CUDA20_MODEL_TYPE` defaults to `llama` for small local configs that may match multiple Swift model registrations. Set it explicitly when deploying another architecture.

`CUDA20_TEMPLATE` defaults to `llama` when Swift cannot infer a chat template from a small local config. Set it explicitly when deploying another architecture.

`prepare_requests.py`, `direct_infer.py`, and `compare_serving.py` provide a fixed-input validation harness. They record direct inference, a no-adapter baseline, and the HTTP response, then check adapter selection, response correspondence, nonzero LoRA weights, and zero Jittor fallback delta. They do not train a LoRA.
