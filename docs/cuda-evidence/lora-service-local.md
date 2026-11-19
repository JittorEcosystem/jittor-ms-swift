# LoRA serving: bounded local CUDA evidence / LoRA 服务：本地 CUDA 限定证据

This page records two **separate** adapted checks of [Swift LoRA deployment](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora). Their model and LoRA assets match, but their effective Jittor/compat runtime sources have not been shown to match. The [formal support row](../support.md#examples-deploy-lora) is not upgraded to a complete pass by this page.

本页记录 [Swift LoRA 服务部署](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora) 的**两次独立**适配检查。两批使用同一模型及 LoRA 资产，但有效 Jittor/compat 运行时源码未证相同；本页不将[正式支持行](../support.md#examples-deploy-lora)提升为整项通过。

## Selected configuration / 选定配置

A local synthetic Llama has one layer, hidden size 32 and vocabulary size 64, with a checkpoint-3 LoRA adapter. The checks used FP32, one NVIDIA CUDA GPU, and Swift Transformers inference. This is neither a public TinyLlama 1.1B checkpoint nor the original 7B/BF16 recipe. The Swift source was [`ff512877`](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); the effective Jittor/compat source was different across the two checks.

本地合成 Llama 为单层、隐藏维度 32、词表 64，配 checkpoint-3 LoRA adapter。检查采用 FP32、单张 NVIDIA CUDA 卡及 Swift Transformers 推理；它不是公开 TinyLlama 1.1B 权重，也不是原 7B/BF16 配方。Swift 源码为 [`ff512877`](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，两批有效 Jittor/compat 源码不同。

| Level / 等级 | Audited bounded outcome / 已核对的限定结果 |
|---|---|
| **L1 and L4** | An earlier run of the original public Swift `tests/deploy/test_logprobs.py::test_pt` node passed: CUDA service, streaming logprobs and usage checks, zero fallback. Its JUnit recorded one pass, zero failures and zero skips. / 较早批次的官方公开节点通过 CUDA 服务、流式 logprobs 与 usage 检查；JUnit 为 1 通过、0 失败、0 跳过，fallback 为 0。 |
| **L2** | A separate task-local check compared all FP32 logits for six inputs with independent native PyTorch. Every position matched within `atol=rtol=1e-5`; maximum absolute error was 1.34e-7 and all argmax positions agreed. JUnit recorded one pass, zero failures and zero skips; exit 0 and fallback 0. This batch used a task-local Jittor/compat source overlay, so it cannot be merged into the earlier run's runtime identity. / 另一任务局部批次将六组输入的全部 FP32 logits 与独立原生 PyTorch 对照，最大绝对差 1.34e-7，逐位置 argmax 全同；JUnit 为 1 通过、0 失败、0 跳过，退出码与 fallback 均为 0。该批使用任务局部 Jittor/compat 源码覆盖层，不能并入较早批次的运行时身份。 |
| **L3** | Not applicable to this inference-only service: no optimizer, scheduler or resumable training state. / 推理服务不适用：没有优化器、调度器或可恢复训练状态。 |

Earlier stream-output and local test-wrapper failures remain retained outside the public repository. The original 7B/BF16 configuration, other LoRA models, production serving and an integrated run on one identical current-default source stack remain unverified. The task-local L2 runner and private fixture are not distributed, so this is an audited result summary, not a repository-runnable reproduction. The [public upstream test](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py) identifies the L1/L4 node but is not itself execution evidence.

早期流输出及任务局部测试包装器失败原件继续仓外保留。原 7B/BF16 配置、其他 LoRA 模型、生产服务，以及同一当前默认源码栈上的整合回归均未验证。L2 运行器与私有 fixture 未发布，因此本页是核对后的结果摘要，不是可直接从仓库运行的复现入口。[上游公开测试源码](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py)只标识 L1/L4 用例，不代替执行原件。
