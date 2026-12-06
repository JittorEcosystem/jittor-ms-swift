# Ovis2.5-2B CUDA 训练验收

[English](ovis2-official-cuda.en.md) · [逐步指标](ovis2-official-cuda.json) · [验收工具](../../tools/task_ovis2_cuda/README.md)

两侧使用固定 Swift 提交 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的 Ovis2 训练脚本、同一份 `AIDC-AI/Ovis2.5-2B` 模型快照以及 LaTeX OCR 手写子集。训练和评估微批量均为 16，梯度累积为 1，最大长度为 4096，使用 BF16 LoRA、FlashAttention 和 padding-free。

| 运行 | Slurm Step | 节点 | GPU | 优化器更新 | 评估次数 | 最终评估 loss | 最终 token 准确率 |
|---|---|---|---|---:|---:|---:|---:|
| 原生 PyTorch CUDA | `243830.0` | `cscg-qh17` | 1 张 RTX 4090 | 1250 | 25 | 0.02628184 | 99.2647% |
| Jittor CUDA | `243863.0` | `cscg-qh17` | 1 张 RTX 4090 | 1250 | 25 | 0.03630515 | 99.2647% |

Jittor 的冻结视觉塔按图像编码并按原顺序合并。视觉窗口整数索引在主机端去重后回到原设备，模型计算继续在 CUDA 上执行。后端回退计数为 0，392 个 LoRA 张量有有限且非零的更新。

最终 adapter 已归档并通过 SHA256 校验，摘要为 `e217151a6fc202d1d42add816e188126d9a0847ca0fbfb7ed944535ba06526c3`。

[官方训练脚本](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/ovis2/train.sh)
