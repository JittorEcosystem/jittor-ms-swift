# Interactive app: bounded local CUDA loopback

This page records one selected result for [`examples/app`](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/app). It does not certify the original recipe or the repository's current default dependency set.

| Check | Observed result |
|---|---|
| Configuration | Local Qwen2-0.5B causal language model; one NVIDIA CUDA GPU; Swift 4.5.2 at ff512877; task-local Jittor/compat 2.0.2 runtime. Effective precision has not been published from the original run. |
| L1 — CUDA execution | Passed for this configuration. The local service reported CUDA execution and zero measured fallback. |
| L2 — independent numerical reference | **Pending.** The response was nonempty, but no independent native PyTorch numerical comparison was established. |
| L3 — training state | Not applicable to this inference-only app check. |
| L4 — public workflow | Passed for this configuration: the public `swift app --base_url` entry connected Gradio to a local HTTP streaming service, submitted one prompt and returned a nonempty incremental response. The generation cap was eight new tokens. |

The task-scoped `test_swift_app_local::test_swift_app_loopback_chat` completed with one passed test, zero failures and zero skips; process exit was zero. The test runner, local asset, original machine-specific command and raw logs remain outside this public repository. The public entry point and flags are reported here to describe the exercised workflow, not as a complete portable reproduction command.

A separate Qwen2.5 app attempt failed before the service started. Its rejected follow-up execution requests remain rejected. This result does not cover that model, external ingress, multiple users, model quality, other backends or full formal-task acceptance.

## 固定版 vLLM 应用回环

官方 `base_url/demo.py` 使用原 Qwen2.5-1.5B-Instruct、流式模式和 2048 token 生成上限。单张 RTX 4090 的原生 PyTorch `229192.0` 与 Jittor `229376.0` 均完成真实 Gradio 聊天并正常退出。两端对相同提示返回完全一致的文本。两端使用不同的 vLLM 版本，Jittor 使用任务局部运行时与 eager 调度。该结果记录一次功能回环，worker 回退计数与 logits 数值对照待补。

## 官方 vLLM 文本应用

`llm/vllm.sh` 使用原 Qwen2.5-7B-Instruct、8192 token 上下文、2048 token 生成上限和流式模式。PyTorch `229672.0` 和 Jittor `229816.0` 各使用一张 RTX 4090，均正常退出。两端对 `Say hello in one short sentence.` 的 Gradio 聊天请求均返回 `Hello!`。Jittor 使用 vLLM 0.29、eager 模式和 Triton attention，PyTorch 使用 vLLM 0.21。该实验记录一次实际交互，未采集 worker 回退计数或 logits 数值对照。

## 独立服务版应用

官方 `base_url/demo.sh` 的模型占位符填入 Qwen2.5-1.5B-Instruct，连接脚本指定的 `127.0.0.1:8000/v1`，保持流式和 2048 token 生成上限。PyTorch `229813.0` 和 Jittor `229823.0` 均在单张 RTX 4090 上完成真实 Gradio 交互，对相同提示均返回 `Hello! How can I assist you today?`。

## 官方 SGLang 文本应用

固定版 `llm/sglang.sh` 保留 Qwen2.5-7B-Instruct、流式模式和脚本推理参数。PyTorch `229817.0` 与 Jittor `230097.0` 都在单张 RTX 4090 上从源码构建并校验 SM89 kernel，然后通过 Gradio 向本地 SGLang 服务发送同一条提示，均返回 `Hello!` 并正常退出。Jittor 使用已验过的稠密模型算子路径。此次记录覆盖一次对话及回复一致性。

## 官方图文应用

固定版 `mllm.sh` 保留 Qwen2.5-VL-7B-Instruct、8192 token 上下文、2048 token 生成上限及图片和视频数量上限。PyTorch `230568.0` 与 Jittor `231091.0` 各使用一张 RTX 4090，上传同一张 256×256 白底红方块图片后均回答 `Red`，并正常退出。Jittor 通过模块补丁注册修复 mRoPE 位置索引写入 NumPy 缓冲区时的 int64 类型转换。两端都跳过合成图文负载的启动显存探测，本次覆盖真实单图请求。先前纯红色图片的 PyTorch 对照答成 `White`，该结果未计入通过。

图文作业将 [兼容模块目录](../../tools/task_app_cuda) 加入 `PYTHONPATH`，由 Jittor 在 vLLM 导入 mRoPE 模块时注册转换逻辑。

[English evidence](app-qwen2-loopback-local.en.md)
