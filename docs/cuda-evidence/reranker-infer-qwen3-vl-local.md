# Original Qwen3-VL reranker: bounded CUDA result / 原始 Qwen3-VL 重排序限定结果

[Official Swift example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reranker.py) · [Validation record](../validation.en.md#examples-infer-demo-reranker-py)

The pinned `run_qwen3_vl_reranker` function used the original public **Qwen3-VL-Reranker-2B** weights and its official image. Verified complete local copies replaced the remote model and image URLs. The candidate used Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) / 4.5.2 and the task-local Jittor/compat adaptation [1d45b307](https://github.com/King-Wood-Shen/jittor/commit/1d45b3070c95288f1dc5f406deefaf172da02827). The `flash_attention_2` interface used a task-local math attention implementation; this does not establish native fused FlashAttention support.

固定源码的 `run_qwen3_vl_reranker` 函数使用原始公开 **Qwen3-VL-Reranker-2B** 权重和官方图像。经过核验的完整本地副本仅替代远端模型与图像 URL。候选使用 Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) / 4.5.2 及任务局部 Jittor/compat 适配 [1d45b307](https://github.com/King-Wood-Shen/jittor/commit/1d45b3070c95288f1dc5f406deefaf172da02827)。`flash_attention_2` 接口使用任务局部 math attention 实现，此结果不证明原生 fused FlashAttention 支持。

| Level / 层级 | Audited bounded result / 已核限定结果 |
|---|---|
| L1 | One NVIDIA CUDA GPU ran the original model and image; model parameters and score were on CUDA, with zero detected fallback. / 单卡 NVIDIA CUDA 运行原始模型和图像；模型参数与分数在 CUDA 上，未检测到回退。 |
| L2 | An independent native PyTorch CUDA eager reference used the same captured multimodal tensors and BF16. Candidate score `0.7742131352`, reference `0.7772998800`; absolute difference `0.0030867457` was below the unchanged `0.01` limit. / 独立原生 PyTorch CUDA eager 对照使用相同多模态张量和 BF16。候选分数 `0.7742131352`、参考分数 `0.7772998800`；绝对差 `0.0030867457` 低于未修改的 `0.01` 阈值。 |
| L3 | Not applicable: this inference function has no training or checkpoint state. / 此推理函数没有训练或检查点状态，不适用。 |
| L4 | The pinned public visual function returned `scores: [0.7742131352424622]` and exited zero. / 固定源码的公开视觉函数返回 `scores: [0.7742131352424622]` 并退出 0。 |

Earlier GQA and import failures remain in the original private record. A native PyTorch SDPA comparison produced an absolute difference of `0.0192981`, exceeding the frozen `0.01` limit; the subsequent independent eager comparison passed without changing the limit. A targeted two-case CUDA compatibility test passed after the source correction, while broader core checks were blocked by unrelated baseline or build prerequisites. This record covers one image and input only. The separate [original text result](reranker-infer-qwen3-text-local.md) remains distinct. Together with the separate text result, the fixed linked example is complete for two tested CUDA configurations; other inputs, native fused attention and broader core checks remain unverified.

较早的 GQA 和导入失败保留在仓外原件。原生 PyTorch SDPA 对照的绝对差为 `0.0192981`，超过冻结的 `0.01` 阈值；随后独立 eager 对照在阈值不变的情况下通过。源码修正后的两例 CUDA 定向兼容测试通过，但更广的 core 检查受独立的基线或构建前提阻挡。本记录仅覆盖一张图像和一组输入；另有独立的[原始文本结果](reranker-infer-qwen3-text-local.md)。与单独的文本结果合并，固定链接用例在两组已测 CUDA 配置内完成；其他输入、原生 fused attention 路径和更广的 core 门仍未验证。

Raw logs, private paths, job identifiers and artifact hashes are retained outside the public repository. / 原始日志、私有路径、作业编号和产物哈希均留在公开仓库之外。
