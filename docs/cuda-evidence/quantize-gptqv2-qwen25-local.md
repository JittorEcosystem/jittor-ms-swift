# GPTQ v2 quantized export: original Qwen2.5 recipe / GPTQ v2 量化导出：原 Qwen2.5 配方

This bounded result covers the fixed [official `gptq_v2.sh` example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/gptq_v2.sh) using Qwen2.5-1.5B-Instruct and the original Chinese and English Alpaca CSV inputs. The tested Swift source is [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); the isolated Jittor implementation is [31181733](https://github.com/King-Wood-Shen/jittor/commit/31181733bd8e1269986c9890b27f3d625985784d). A complete local copy of the public model and datasets replaced remote identifiers. Explicit `--model_type qwen2 --template qwen2_5` selected the original registry identity; the shell file was not run literally.

本限定结果覆盖固定版本[官方 `gptq_v2.sh` 示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/gptq_v2.sh)，使用 Qwen2.5-1.5B-Instruct 和原中英 Alpaca CSV 输入。实测 Swift 源码为 [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，任务局部 Jittor 实现为 [31181733](https://github.com/King-Wood-Shen/jittor/commit/31181733bd8e1269986c9890b27f3d625985784d)。完整的公开模型和数据本地副本替代远端标识；另用 `--model_type qwen2 --template qwen2_5` 确认原注册身份，因此没有逐字执行 shell 文件。

| Level / 层级 | Audited result / 已核结果 |
|---|---|
| L1 | One CUDA GPU exported and reloaded native and adapted GPTQ v2 artifacts in BF16; all 151936 logits on the fixed five-token input were finite. / 单卡 CUDA 以 BF16 导出并重载原生与适配侧 GPTQ v2 产物；固定五 token 输入的 151936 个 logits 均有限。 |
| L2 | Independent native Torch CUDA on the same input: mean absolute logit error 0.016019 (limit 0.10), relative L2 0.006035 (limit 0.10), Top-10 overlap 10 (minimum 8). / 同输入独立原生 Torch CUDA 对照：平均绝对差 0.016019（阈值 0.10）、相对 L2 0.006035（阈值 0.10）、Top-10 重合 10（下限 8）。 |
| L3 | Export-only workflow; training state and resume do not apply. / 仅导出，训练状态与恢复不适用。 |
| L4 | Public Swift `export` retained `--quant_method gptq_v2 --quant_bits 4 --quant_n_samples 256 --quant_batch_size 1 --max_length 2048`; the original Chinese and English CSV files provided 500 rows each. Persisted quantized weights were audited after export. / 公开 Swift `export` 保留原量化参数；原中英 CSV 各提供 500 行，导出后核查持久化量化权重。 |

The selected export and comparison exited successfully. Earlier failed attempts remain in the private record. A separate FP16 reload diagnostic failed under this BF16 export; FP16 was not the acceptance precision. The linked directory has 18 scripts: this batch adds bounded evidence for `gptq_v2.sh`, bringing the number of distinct scripts with bounded evidence to four. The other 14 scripts, other models, speed and peak memory are unverified. This is not a whole-row pass. Machine-specific commands, raw logs and runtime identities remain outside this repository.

选定导出与数值对照成功退出，早期失败仍留在仓外原件。另行 FP16 重载诊断在本次 BF16 导出下失败，FP16 不是验收精度。固定目录共有 18 个脚本；本批为 `gptq_v2.sh` 新增限定证据，使有证据的不同脚本达到四个。其余 14 个脚本、其他模型、速度和峰值显存仍未验证，不构成整行通过。机器专用命令、原始日志与运行身份留在仓外。
