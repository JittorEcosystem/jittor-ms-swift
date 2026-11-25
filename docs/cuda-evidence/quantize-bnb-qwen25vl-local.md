# Qwen2.5-VL BNB quantization on CUDA / Qwen2.5-VL BNB CUDA 量化

Both runtimes ran the pinned Swift script with the original Qwen2.5-VL-3B-Instruct model and BitsAndBytes 0.50.2 on one RTX 4090. The export and CUDA reload passed in PyTorch step `203522.0` and Jittor step `203569.0`. Jittor reserved a peak of 10.47 GiB for export and 3.45 GiB for reload. [Official script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/bnb.sh) · [Jittor implementation](https://github.com/King-Wood-Shen/jittor/commit/25959ad8cca6248eac79dd19b55fa1814b38cbd2)

两端均在单张 RTX 4090 上使用原模型 Qwen2.5-VL-3B-Instruct 和 BitsAndBytes 0.50.2 执行固定版本脚本。PyTorch Step `203522.0` 与 Jittor Step `203569.0` 均完成导出和 CUDA 重载。Jittor 导出与重载的显存预留峰值分别为 10.47 和 3.45 GiB。

The small NF4 test matched packed weights and dequantized values exactly, with zero output MAE. Reload verified 252 quantization states, matching token IDs and image grid, and 151,936 finite logits. The fixed image test had equal Top-1, 10/10 Top-10 overlap, MAE 0.08727 and relative L2 0.01641.

NF4 小张量的打包权重和反量化值逐值一致，矩阵乘输出 MAE 为 0。重载校验覆盖 252 个量化状态、相同的输入 token 与图像网格，以及 151,936 个有限 logits。固定图像测试的 Top-1 相同，Top-10 重合 10/10，MAE 为 0.08727，相对 L2 为 0.01641。

[Acceptance receipt / 验收记录](quantize-bnb-qwen25vl/acceptance.json)
