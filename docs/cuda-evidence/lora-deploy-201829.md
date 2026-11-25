# Official dynamic LoRA deployment on CUDA / 官方动态 LoRA CUDA 部署

固定 Swift 提交为 [`ff512877`](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。两轮均执行原版 `examples/deploy/lora/server.sh` 和 `client.py`，使用 Qwen2.5-7B-Instruct BF16、ModelScope 的 `swift/test_lora` 与 `swift/test_lora2`。单张 RTX 4090 上通过启动包装器将服务端上下文设为 32768，客户端仍使用原提示词、temperature 0 和 512 token 输出上限。

Both runs executed the pinned Swift server and client files with Qwen2.5-7B-Instruct in BF16 and the two published ModelScope adapters. A launcher wrapper set the server context limit to 32,768 on one RTX 4090. The prompt, temperature and output cap came from the original client.

| Backend / 后端 | Slurm Step | Result / 结果 |
|---|---|---|
| Native PyTorch 2.11.0+cu130, vLLM 0.21.0 | `201777.0` | COMPLETED, `0:0`, three HTTP 200 responses |
| Jittor and compat 2.0.2, jittor-vllm 2.0.0.dev6, vLLM 0.29.0 | `201829.0` | COMPLETED, `0:0`, three HTTP 200 responses, zero worker fallback |

两轮的 `/v1/models` 顺序都是基座、`lora1`、`lora2`。原客户端按 `lora1`、基座、`lora2` 顺序发出请求，分别得到 swift-robot、Qwen 和 Xiao Huang。第一条仅句末标点不同，基座和第二个 LoRA 的措辞有差异。三次请求后的 RPC 均从同一个独立 Jittor CUDA worker 返回，确认 7,615,616,512 个模型参数为 `jt.Var`，位于 `cuda:0`，回退计数为零。

The client exercised `lora1`, the base model, then `lora2`. Both runs identified the models as swift-robot, Qwen and Xiao Huang, respectively. The first response differed only in terminal punctuation. The base and second-adapter responses used different wording. Post-request RPCs confirmed 7,615,616,512 Jittor CUDA model parameters and zero fallback in the same spawned worker for all three requests.

Jittor 使用 PEFT 0.19.1、CUDA 13.0、eager、TRITON_ATTN、V1 model runner、1,946,157,056 字节 KV 缓存及 Triton 桥启动前后同步。任务局部补丁保留 Triton 内核签名声明的 `launch_pdl` 参数，独立 CUDA 回归覆盖该路径。默认 131072 token 配置在此单卡上超过原生 vLLM 的实测 KV 容量。

The Jittor run used PEFT 0.19.1, CUDA 13.0, eager execution, TRITON_ATTN, the V1 model runner, a 1,946,157,056-byte KV cache, and synchronization around bridge launches. The task-local patch preserved the declared `launch_pdl` kernel argument. A CUDA regression exercised the binding before startup. The default 131,072-token context exceeded the native vLLM cache budget on this GPU.

[Acceptance receipt / 验收记录](lora-deploy-201829/acceptance.json) · [Triton patch / Triton 补丁](lora-deploy-201829/triton-kernel-launch-option-binding.patch) · [CUDA binding regression / 参数绑定回归](lora-deploy-201829/check_launch_pdl.py) · [Worker audit / Worker 取证](lora-deploy-201829/audit_worker.py)
