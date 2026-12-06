# MiniCPM-V-4.6 CUDA 训练验收

[English](minicpmv-official-cuda.en.md) · [逐步指标](minicpmv-official-cuda.json) · [复现入口](../../tools/task_minicpmv_cuda/README.zh.md)

固定 Swift 提交 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的官方 MiniCPM-V 示例使用 `OpenBMB/MiniCPM-V-4.6` 和 LaTeX OCR 手写子集。训练集 19,987 条，评估集 13 条。配置为单张 RTX 4090、BF16 LoRA、微批量 1、梯度累积 16 步、最大长度 2048，训练一轮。

| 运行 | Slurm Step | 节点 | 优化器更新 | 评估次数 | 最终评估 loss | 最终 token 准确率 |
|---|---|---|---:|---:|---:|---:|
| 原生 PyTorch CUDA | `226856.0` | `cscg-qh09` | 1250 | 25 | 0.06818645 | 98.5294% |
| Jittor CUDA | `242459.0` | `cscg-qh13` | 1250 | 25 | 0.07530473 | 98.5294% |

Jittor 通过 checkpoint 恢复第 100 步的模型、优化器和调度器状态，完成剩余更新。后端回退为 0，372 个 LoRA 张量均有有限且非零的变化。针对 6144 通道、长度为 4 的 CUDA 深度卷积，运行入口使用切片乘加和 FP32 累加，保留 BF16 输出。4 个 worker 预取原始样本，训练线程执行分词和张量拼批。

最终 `adapter_model.safetensors` 已保存并校验，SHA256 为 `1efa9c82d95ee0222db463380103b145bc8b2543cfeaa754c4110a4b280ba5b6`。

[官方训练脚本](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/minicpmv/train.sh)
