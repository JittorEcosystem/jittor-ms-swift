# Qwen3 embedding inference on CUDA / CUDA 向量嵌入推理

Swift 固定版本的默认图文分支和原文本函数分别通过单卡 CUDA 验收。两组均从原模型权重加载，使用原请求和 FlashAttention 2，并比较原脚本的点积得分及完整输出向量。 [上游脚本](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_embedding.py) · [机器可读验收](qwen3-demo-embedding-cuda/acceptance.json) · [Slurm 记录](qwen3-demo-embedding-cuda/steps.txt)

| 原模型 / Original model | 精度 / Precision | Step / Node / GPU | 向量维数 / Dimensions | 最低余弦 / Min cosine | 最大向量差 / Max vector error | PyTorch 得分 | Jittor 得分 | 得分绝对差 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3-VL-Embedding-2B` | BF16 | `215378.0` / `cscg-qh15` / 1 × RTX 4090 | 2048 | 0.999320634 | 0.003173828 | 0.713466465 | 0.722005069 | 0.008538604 |
| `Qwen/Qwen3-Embedding-4B` | FP16 | `215379.0` / `cscg-qh15` / 1 × RTX 4090 | 2560 | 0.999996508 | 0.000427246 | 0.753570855 | 0.754170954 | 0.000600100 |

默认图文分支使用 `run_qwen3_vl_emb` 的原文本和原 JPEG 图文请求，文本分支单独调用 `run_qwen3_emb` 的原查询和文本。原生 PyTorch 2.11.0 CUDA 在同一张卡、相同模型权重和 Transformers 4.57.6 下独立运行。逐向量要求余弦至少 0.999、最大绝对差至多 0.01。原脚本点积的绝对差至多 0.01，各端点积都从其导出的向量独立复算。 [图文 Jittor 向量](qwen3-demo-embedding-cuda/vl/jittor.json) · [图文 PyTorch 向量](qwen3-demo-embedding-cuda/vl/native.json) · [文本 Jittor 向量](qwen3-demo-embedding-cuda/text/jittor.json) · [文本 PyTorch 向量](qwen3-demo-embedding-cuda/text/native.json)

The selected runtime used Jittor 2.0.2, CUDA 13 and the official FlashAttention CUDA extension with `backend_fallback=error`. The task runner supplies the CUDA 13 link-time library directory. The task-local capture runner restores floating parameters left in FP32 by the compatibility model loader to the recipe's BF16 or FP16 immediately before inference and preserves buffers. The text compatibility path materializes contiguous Q, K and V before calling the same fused dense FlashAttention operation. Both backends check the full set of parameter dtypes before inference. The runtime source bundle is identified by SHA-256 `e01e2bf9193c3b8d017694cb43b6de5adb25d5a21c50c96ce4bf504624222631`. [Related Qwen3-VL runtime and build configuration](qwen3-vl-training-4090.md)

Set `SWIFT_SOURCE` to the checkout at the linked revision and stage the original model directories relative to the working directory. Use the [capture runner](qwen3-demo-embedding-cuda/capture.py) with `vl` or `text`, then `native` or `jittor` and an output path. Run the [comparison](qwen3-demo-embedding-cuda/compare.py) against the matching `native.json` and `jittor.json` in each branch directory. The linked source script has SHA-256 `796be1b797e6cd416d67e9cbb9eaf6b6a0df0efc9077f5bfafb3f9a1d55031fd`. [VL weight manifest](qwen3-demo-embedding-cuda/vl-model.sha256) · [Text weight manifest](qwen3-demo-embedding-cuda/text-model.sha256)

早期图文运行依次暴露了运行时归档缺文件、CUDA 静态库搜索路径、权重加载精度及复测脚本环境继承问题。文本首次对照失败定位到第一层 dense FlashAttention 的非连续布局。连续化后，该层探针的最大绝对差从 0.426544 降至 0.000031，之后重跑原脚本并通过全部向量和得分断言。 [布局诊断](qwen3-demo-embedding-cuda/dense-layout-diagnostic.json) · [早期替代模型证据](embedding-infer-qwen2-local.md)
