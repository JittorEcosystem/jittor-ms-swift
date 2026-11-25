# Qwen3.5 multimodal FP8 export on CUDA / Qwen3.5 多模态 FP8 的 CUDA 导出

Both runtimes executed the original Swift multi-modal FP8 script on a single RTX 4090 using the original Qwen/Qwen3.5-4B model and checksum-verified public weights. The independent PyTorch run used 2.11.0+cu130. Both runtimes used Transformers 5.2.0. [Pinned Swift script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/fp8.sh) · [Jittor implementation](https://github.com/King-Wood-Shen/jittor/commit/0b90b3ee2f8ae6c179164c86dbca0ef80cb5334b)

两端均在单张 RTX 4090 上原样执行 Swift 多模态 FP8 脚本，使用原 Qwen/Qwen3.5-4B 模型及经校验的公开权重。独立原生对照使用 PyTorch 2.11.0+cu130，两端均使用 Transformers 5.2.0。[固定版本 Swift 脚本](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/fp8.sh) · [Jittor 实现](https://github.com/King-Wood-Shen/jittor/commit/0b90b3ee2f8ae6c179164c86dbca0ef80cb5334b)

| Check / 检查 | Result / 结果 |
|---|---|
| Original script and CUDA reload / 原版脚本及 CUDA 重载 | Native Step `202425.0` and Jittor Step `203361.0` completed. The fifth Jittor attempt reused the artifact exported earlier in the same Step and used the verified source for reload. / 原生 Step `202425.0` 和 Jittor Step `203361.0` 正常退出。Jittor 第五轮用已经核对的源码重载，复用同一 Step 先前导出的产物。 |
| Persisted tensors / 持久化张量 | 200 E4M3FN weights, 200 inverse scales, 128 × 128 blocks. / 200 个 E4M3FN 权重、200 个逆尺度，分块大小为 128 × 128。 |
| Image inference / 图像推理 | Matching token IDs and visual grid [1, 16, 16]. All 248,320 finite logits matched exactly. MAE 0.0 (limit 0.10), relative L2 0.0 (limit 0.10), Top-1 matched and Top-10 overlap 10/10 (minimum 8). / Token ID 和视觉网格一致，248,320 个有限 logits 逐值相同。MAE 为 0，相对 L2 为 0，Top-1 一致，Top-10 重合 10/10。 |
| CUDA residency and memory / CUDA 设备及显存 | All reloaded parameters on CUDA, zero Jittor backend fallbacks. Peak reserved GPU memory was 11.40 GiB during export and 5.37 GiB during reload. / 重载参数均在 CUDA，Jittor 后端回退为 0。导出预留显存峰值 11.40 GiB，重载为 5.37 GiB。 |

Small CUDA comparisons covered FlashAttention, visual normalization and convolutions, language RMSNorm, DeltaNet cumulative sum and triangular update, and the gated SiLU. The evidence covers L1/L2/L4 for this configuration and one fixed RGB image. L3 is inapplicable to the export workflow. Other models, input types and devices require independent validation.

CUDA 小张量对照覆盖 FlashAttention、视觉归一化及卷积、语言 RMSNorm、DeltaNet 累加及三角更新和门控 SiLU。此结果覆盖该配置及一张固定 RGB 图像的 L1/L2/L4。L3 不适用于导出流程。其他模型、输入类型和设备需独立验收。

[Acceptance receipt / 验收记录](quantize-fp8-qwen35/acceptance.json)
