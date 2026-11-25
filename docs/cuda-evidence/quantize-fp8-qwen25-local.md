# Official Qwen2.5 FP8 export / 官方 Qwen2.5 FP8 量化导出

固定 Swift 提交 [`ff512877`](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的 [`fp8.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/fp8.sh) 在单张 RTX 4090 上原样执行。工作目录通过本地完整快照解析官方 Qwen2.5-3B-Instruct，保留模型标识和量化参数。原生对照使用 PyTorch 2.11.0+cu130。Jittor 与 compat 2.0.2 使用任务局部源码，Transformers 两侧均为 4.56.2。

Both runs executed the pinned shell script on one RTX 4090. The working directory resolved the original Qwen2.5-3B-Instruct identifier to its complete local snapshot. The model identifier and quantization arguments were preserved. Native PyTorch 2.11.0+cu130 and task-local Jittor and compat 2.0.2 both used Transformers 4.56.2.

Jittor 实现见 [`b5daf8da0`](https://github.com/King-Wood-Shen/jittor/commit/b5daf8da0e06a63a0617f893727810cc3c357681)。官方导出及数值验收独立通过。随后追加的广泛测试导致同一 Slurm Step 非零退出；清单门禁及 12 项定向回归在 `201999.0` 通过。

The Jittor implementation is recorded at [`b5daf8da0`](https://github.com/King-Wood-Shen/jittor/commit/b5daf8da0e06a63a0617f893727810cc3c357681). The official export and numerical acceptance passed independently. A broad suite appended to that Step returned a nonzero exit. The manifest check and 12 focused regressions then passed in `201999.0`.

| Check / 检查 | Result / 结果 |
|---|---|
| Native PyTorch CUDA export and reload / 原生导出和重载 | `201837.0` |
| Jittor CUDA original script and reload / Jittor 原脚本与重载 | `201990.0` |
| Persisted FP8 tensors / 持久化 FP8 权重 | 252 E4M3FN weights, 252 inverse scales, 128 × 128 blocks / 252 个权重、252 个逆尺度、128 × 128 分块 |
| Fixed five-token logits / 固定五 token 的 logits | 151,936 finite values; MAE 0.0 (≤ 0.10), relative L2 0.0 (≤ 0.10), Top-10 overlap 10/10 (≥ 8) / 151,936 个有限值，逐值一致 |
| Device / 设备 | All reloaded parameters on CUDA, Jittor fallback count 0 / 重载参数均在 CUDA，Jittor 后端回退为 0 |
| Jittor peak reserved GPU memory / Jittor 峰值预留显存 | Export 7,053,770,752 bytes (6.57 GiB), reload 3,430,940,672 bytes (3.20 GiB) / 导出 6.57 GiB，重载 3.20 GiB |

小张量对照覆盖 CPU/CUDA E4M3FN 转换、原生与 Jittor 的 safetensors 互读，以及 CUDA 权重分块量化、激活量化与 W8A8 GEMM。独立交叉诊断中，两端导出的 686 个张量逐字节一致。此次证据覆盖该 CUDA 配置的 L1/L2/L4，导出流程的 L3 不适用。其余 FP8 模型、设备和仓库默认版本需要独立验收。

Small-tensor checks covered CPU/CUDA E4M3FN casts, native and Jittor safetensors interoperability, and CUDA block weight quantization, activation quantization and W8A8 GEMM. An independent cross-backend diagnostic matched all 686 exported tensors byte for byte. The evidence covers L1/L2/L4 for this CUDA configuration. L3 is inapplicable to export. Other FP8 models, devices and the repository's default runtime pin require separate validation.

[Acceptance receipt / 验收记录](quantize-fp8-qwen25/acceptance.json)
