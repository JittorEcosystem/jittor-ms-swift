# Qwen3 vLLM reasoning parser on CUDA / Qwen3 单卡 CUDA 推理输出解析

The unchanged [Swift official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_vllm_reasoning_parser.py) ran in Step `200537.0` on `cscg-qh06`, one RTX 4090, and completed with exit `0:0`. Non-streaming returned reasoning, the correct comparison of 9.11 and 9.8, and a finish reason. Streaming returned reasoning deltas and final content with 42. The acceptance checker passed and all five process-start audits reported zero fallbacks.

官方 Swift 原脚本在 `cscg-qh06` 的一张 RTX 4090 上跑完，Step `200537.0`，退出码 `0:0`。非流式请求返回推理、正确的 9.11 与 9.8 比较结果，以及结束原因。流式请求返回推理增量和包含 42 的最终正文。原语义断言全部通过，5 个进程的启动审计均为零回退。

Qwen/Qwen3-8B ran in BF16 with vLLM 0.11.0 PIECEWISE and `enforce_eager=False`. Jittor executed 2,260 decoder forwards, 81,288 real-request attention calls, and 6,756 CUDA Graph replays of pure regions. The adapter kept the outer vLLM CUDA Graph disabled so the attention path used current KV-cache metadata.

Qwen/Qwen3-8B 使用 BF16、vLLM 0.11.0 PIECEWISE 和 `enforce_eager=False`。Jittor 完成 2,260 次解码器前向、81,288 次实际请求的注意力调用及 6,756 次纯计算区域 CUDA Graph 重放。适配层关闭 vLLM 外层 CUDA Graph，注意力继续读取当前 KV 缓存的元数据。

## Reproduction / 复现配置

- Use the [Swift 4.5.2 source patch](realworldqa-vllm-piecewise-200504/swift.patch) for the tested commit `4dabd90cc9d2409e562c656a2cffb93729e1c0de`. Apply the [Jittor patch](qwen3-reasoning-parser-200537/jittor.patch) on base `088593618715165c13c79db6b796e786a35a27e2` for tested source `f683cd1c90fbdaa9b3716f938646cfd49ab567f7`.
- Apply the [eager baseline package patch](realworldqa-vllm-eager-200113/vllm.patch) and [observed compilation patch](qwen3-reasoning-parser-200537/vllm-observed.patch) to the vLLM 0.11.0 package. Capture the Qwen3 graph using the [native vLLM graph exporter](realworldqa-vllm-piecewise-200504/observe_with_bindings.py) with PyTorch 2.8.0 and `VLLM_ENABLE_V1_MULTIPROCESSING=0`, omitting the RealWorldQA TSV argument. The accepted graph came from Step `200375.0` and had SHA-256 `a1d3e7078beb6d6c8a98be00dbc3e387799ff609213c6a3c4e283f2cd861c1e2`.
- Run the [entry wrapper](qwen3-reasoning-parser-200537/entry.py) with the graph, unchanged Swift example, and a new evidence directory. Stage the model under `Qwen/Qwen3-8B` relative to the working directory. The wrapper enables thinking for the selected `qwen3` parser and sets single-card capacity to 16,384 context tokens, 2,048 batched tokens and four sequences. The two original prompts, temperature 0.7 and `max_tokens=8192` are preserved.
- Use `JITTOR_TORCH_SHIM=1`, `JITTOR_TORCH_ALLOW_STUB=0`, `JT_USE_CUDA=1`, `auto_graph_replay=0`, `JT_VLLM_OBSERVED_COMPILE=1` and `VLLM_ENABLE_V1_MULTIPROCESSING=0`. Put the [audit directory](qwen3-reasoning-parser-200537/audit) first on `PYTHONPATH`. Set `JITTOR_COMPAT_ROOT` and `BERT_COMPAT_SOURCE` to the absolute Jittor Python package directory, `BERT_COMPAT_SOURCE_COMMIT` to its source commit, `BERT_RUN_DIR` to the evidence directory and `BERT_DIAG_NAME=official-parser`. Capture the process output in `official-parser.log` and run the [checker](qwen3-reasoning-parser-200537/check_original_parser_v2.py) with the evidence directory and original entry exit code.
- 原例程 SHA-256 为 `91a9cedc6c4c81e615e3ca38cfd3470d4c2712ca77c1bc0d15ca277a005f42a1`。以上配置保留两条原始提示和采样参数。验收覆盖该单卡实例。独立原生对照另有一条 32 token 生成记录，完整两条原始请求的原生数值对照仍待验证。

| Artifact / 产物 | SHA-256 |
|---|---|
| Acceptance JSON / 验收结果 | `1ded2aa378799fe5ea9835346df65072a385da22adda36eb1b7a2986f6c6f4a5` |
| Compiled worker JSON / 编译进程记录 | `0a7eb7ec3f5a8fec7a24aace3a45752f1dda05090ed88eeccaa41a05349627cd` |
| Official parser log / 原例程日志 | `09bf504d2b9a45c414000647d1764e2850d623741584ce23ae3408af5f303d55` |
