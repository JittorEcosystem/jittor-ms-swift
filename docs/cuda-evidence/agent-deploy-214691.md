# Agent serving on one RTX 4090 / 单卡 RTX 4090 Agent 服务部署

The [pinned Agent example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/agent) ran with Qwen2.5-7B-Instruct in BF16, vLLM, Hermes, and an 8,192-token context. Both runs launched the pinned service script with a local copy of the same model and bound it to loopback. The native run also executed the original client with only its local port changed.

两次实跑均使用固定上游服务脚本，模型为 Qwen2.5-7B-Instruct BF16，使用 vLLM、Hermes 和 8192 token 上下文。服务使用同一模型本地快照，只监听本机。原生作业还跑了仅修改本地端口的官方客户端。

| Backend / 后端 | Slurm | Result / 结果 | Sampled GPU peak / 显存采样峰值 |
|---|---|---|---:|
| Native PyTorch 2.11.0+cu130, vLLM 0.21.0 | `214654.batch` | COMPLETED 0:0 | 21,762 MiB |
| Jittor and compat 2.0.2, jittor-vLLM 2.0.0.dev6, vLLM 0.29.0 | `214691.batch` | COMPLETED 0:0 | 18,330 MiB |

The common acceptance client reused the official weather prompt and tool schema. In both response modes it assembled the tool call, returned a fixed tool result under the matching call ID, and checked the final answer. Both backends requested `get_current_weather` with `Beijing, China` and `celsius`, then reported 32°C, sunny skies and 50% humidity. Final wording differed. Four Jittor worker RPCs confirmed that all 7,615,616,512 parameters were Jittor variables on `cuda:0` and that the fallback counter stayed at zero.

两套后端用同一验收客户端复用原问题和工具定义。流式和非流式均完成工具调用、按调用 ID 回填固定结果、生成最终回答。两侧的工具名与参数完全一致，最终回答均包含 32°C、晴与湿度 50%，措辞有差异。四次请求后的 RPC 确认 7,615,616,512 个参数均为 `cuda:0` 上的 Jittor 变量，回退计数均为零。

The candidate used eager execution, Triton attention, one active sequence, and an explicit 1,946,157,056-byte KV cache. The first candidate reached model discovery and timed out on cold compilation during its first generation request. The passing retry reused the compiled cache and allowed 600 seconds per request. The receipt covers functional HTTP parity on this selected configuration. Other models, concurrency, logits and performance comparisons are outside this acceptance.

候选使用 eager、Triton attention、单活动序列及 1,946,157,056 字节 KV 缓存。首次候选通过模型发现，首个生成请求在冷编译期间超时。通过的复测复用编译缓存，并将单请求超时设为 600 秒。本次验收覆盖所测配置的 HTTP 功能对照，其他模型、并发、logits 和性能对比未验。

[Machine-readable receipt / 验收回执](agent-deploy-214691.json) · [Reproduction / 复现入口](../../tools/task_agent_deploy_cuda/run.sh)
