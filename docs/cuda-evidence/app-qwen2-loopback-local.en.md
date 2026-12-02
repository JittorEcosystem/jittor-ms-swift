# Swift app loopback on CUDA

The earlier Qwen2-0.5B case exercised a local HTTP streaming service through the public Swift app CLI and measured zero fallback.

The pinned `base_url/demo.py` later ran its original Qwen2.5-1.5B-Instruct model, streaming mode, and 2048-token generation limit. Native PyTorch step `229192.0` and Jittor step `229376.0` each completed one Gradio chat on a single RTX 4090 and exited successfully. Both produced identical reply text for the same prompt. They used different vLLM versions. The Jittor run used a task-local runtime and eager scheduling. This is functional evidence for that chat. Worker fallback counters, logit comparison, and the remaining app entrypoints are pending.

## Official vLLM text app

The pinned `llm/vllm.sh` kept Qwen2.5-7B-Instruct, the 8,192-token context limit, the 2,048-token generation limit, and streaming. PyTorch step `229672.0` and Jittor step `229816.0` each used one RTX 4090 and exited successfully. Both returned `Hello!` to the Gradio prompt `Say hello in one short sentence.` Jittor used vLLM 0.29 with eager execution and Triton attention. PyTorch used vLLM 0.21. The evidence covers one actual interaction. Worker fallback counters and logit comparison were unavailable for this run.

## App with a separate service

The pinned `base_url/demo.sh` populated its model placeholder with Qwen2.5-1.5B-Instruct and connected to the script's `127.0.0.1:8000/v1` endpoint. It retained streaming and the 2,048-token generation limit. PyTorch step `229813.0` and Jittor step `229823.0` each completed a real Gradio interaction on one RTX 4090. Both returned `Hello! How can I assist you today?` to the same prompt.

## Official SGLang text app

The pinned `llm/sglang.sh` kept Qwen2.5-7B-Instruct, streaming, and the script's inference parameters. PyTorch step `229817.0` and Jittor step `230097.0` each built and checked the SM89 kernel on one RTX 4090. Both sent the same Gradio prompt to the local SGLang service, returned `Hello!`, and exited successfully. The Jittor run reused the validated dense-model operator path. This evidence covers one chat and reply agreement.

[中文证据](app-qwen2-loopback-local.md)
