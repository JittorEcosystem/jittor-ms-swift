# Qwen2.5-VL-3B-Instruct AWQ on CUDA / CUDA 多模态 AWQ

PyTorch 2.11.0+cu130 and Jittor ran the pinned Swift script on one RTX 4090 with the original model, four calibration datasets, 256 requested samples, a 2,048-token limit and a 12-frame video limit. Both used Transformers 4.51.3, AutoAWQ 0.2.9 and Decord. The calibration assembled 48 sequences and 98,304 tokens after preprocessing. Both runtimes isolated the KV cache during calibration and independently reloaded the packed weights in FP16. [Official script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/awq.sh) · [Jittor commit](https://github.com/King-Wood-Shen/jittor/commit/f1467c441001a9034690683a84bdefbaacf67b46)

PyTorch 2.11.0+cu130 与 Jittor 在单张 RTX 4090 上运行固定版本的 Swift 脚本，保留原模型、四个校准数据集、256 条请求采样、2,048 token 长度限制和 12 帧视频限制。两端使用 Transformers 4.51.3、AutoAWQ 0.2.9 和 Decord。预处理后校准包含 48 个序列、98,304 个 token。两端均隔离量化校准期间的 KV 缓存，并独立以 FP16 重载打包权重。

| Runtime / 运行时 | Slurm Step | Export reserved / 导出峰值预留 | Reload reserved / 重载峰值预留 |
| --- | --- | ---: | ---: |
| PyTorch | `205169.0` | 18.91 GiB | 3.28 GiB |
| Jittor | `205521.0` | 16.29 GiB | 3.33 GiB |

Both reloads verified 252 groups each of packed weights, zeros and scales, identical token IDs and visual grid, and 151,936 finite logits. Mean absolute error was 0.0956622 with a limit of 0.10, relative L2 was 0.0239769 with a limit of 0.10, and Top 1 and all ten Top 10 entries matched. The Jittor job exited successfully. The PyTorch job completed export and reload before its retained allocation expired.

两端重载均验证了 252 组打包权重、零点和缩放系数，token ID 与视觉网格一致，151,936 个 logits 均为有限值。平均绝对误差 0.0956622、相对 L2 误差 0.0239769，均在 0.10 阈值以内，Top 1 对齐，Top 10 全部匹配。Jittor 作业正常退出，PyTorch 在保留的租约到期前已完成导出和重载。

[Acceptance receipt / 验收记录](quantize-awq-qwen25vl/acceptance.json)
