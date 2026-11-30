# Qwen3 embedding service on CUDA / CUDA 向量嵌入服务

Both unchanged Swift entrypoints used the original Qwen/Qwen3-Embedding-0.6B snapshot in BF16. The config and model weight hashes matched across jobs. Each step used one RTX 4090 and exited `0:0`. [Machine-readable acceptance](qwen3-embedding-service-214851-214945/acceptance.json)

| 官方入口 / Official entrypoint | Step / 节点 | CUDA result / CUDA 结果 |
| --- | --- | --- |
| [server.sh](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding/server.sh) | `214851.0` / `cscg-qh06` | SGLang 0.4.6, model listing, two single texts and one ordered list request through `/v1/embeddings`. |
| [client.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding/client.py) | `214945.0` / `cscg-qh10` | vLLM 0.11.0 eager, original prompt through `/v1/chat/completions`, 1,024 finite values and zero Jittor backend fallbacks at response capture. |

SGLang 返回两个不同的 1024 维向量，列表顺序与单条请求一致。独立原生 PyTorch 2.11.0 CPU FP32 使用相同权重，以最后一个有效 token 池化并归一化。SGLang 两条余弦相似度为 0.999888 和 0.999904，最大绝对差约 0.002056。vLLM 返回原始池化向量，其范数约 112.13，用于对照时再归一化，余弦相似度为 0.999897，最大绝对差约 0.001781。 [SGLang HTTP 输出](qwen3-embedding-service-214851-214945/vectors.json) · [vLLM 向量](qwen3-embedding-service-214851-214945/vllm-vector.json) · [参考向量](qwen3-embedding-service-214851-214945/oracle.json)

## Runtime / 运行配置

- SGLang used the [existing validated CUDA 13 task runtime and kernel overlay](sglang-demo-201406.md) with Transformers 4.51.1 and dacite 1.9.2. Use the [deployment bootstrap](qwen3-embedding-service-214851-214945/demo_bootstrap.py) through a `swift` wrapper, with `SGLANG_PYTORCH_FX_PYTREE` pointing to the reference Torch FX pytree module. It maps the original embedding checkpoint keys to the causal wrapper's model namespace and handles list requests through the validated single-text route. Set library search paths for the runtime's PyTorch and NVIDIA libraries and use `backend_fallback=error`.
- vLLM 使用 Jittor `4a7de7b85fca354041cd9725beae40dcdf684359`、[既有 vLLM eager 运行配置](realworldqa-vllm-eager-200113.md)和任务局部 Swift 源码。对 Swift 的副本运行[适配脚本](qwen3-embedding-service-214851-214945/prepare.py)，将 `SWIFT_EMBEDDING_VECTOR` 指向产物文件，设置 `VLLM_USE_V1=1`、`VLLM_ENABLE_V1_MULTIPROCESSING=0` 和 `backend_fallback=error`。默认编译路径曾因栈中缺少 FP8 融合算子而退出。eager 验收覆盖原 BF16 模型、vLLM 服务和原客户端请求。
- Stage the [same model files](qwen3-embedding-service-214851-214945/model.sha256) under `Qwen/Qwen3-Embedding-0.6B` relative to the working directory. Run the original server followed by the included [HTTP assertions](qwen3-embedding-service-214851-214945/check.py) and [native reference](qwen3-embedding-service-214851-214945/oracle.py), and run the original vLLM client independently. Production throughput and other model configurations were outside this validation.
