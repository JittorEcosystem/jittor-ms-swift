# Qwen2.5 GPTQ export: selected CUDA configuration / Qwen2.5 GPTQ 导出：选定 CUDA 配置

This bounded result follows the fixed [official `gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/gptq.sh). The tested [Swift revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) and isolated [Jittor implementation](https://github.com/King-Wood-Shen/jittor/commit/31181733bd8e1269986c9890b27f3d625985784d) used the complete original Qwen2.5-1.5B-Instruct weights and original Chinese and English Alpaca calibration data, 500 rows each. A verified local copy replaced the public remote IDs; explicit `--model_type qwen2 --template qwen2_5` selected the same registered model identity. The shell file was not executed literally.

本限定结果对应固定[官方 `gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/gptq.sh)。实测 [Swift 版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)和隔离的 [Jittor 实现](https://github.com/King-Wood-Shen/jittor/commit/31181733bd8e1269986c9890b27f3d625985784d)使用原 Qwen2.5-1.5B-Instruct 完整权重以及原中英 Alpaca 校准数据各 500 行。经核对的本地完整副本替代公开远端 ID，显式 `--model_type qwen2 --template qwen2_5` 保持相同注册模型身份；未逐字执行 shell 文件。

| Level / 层级 | Audited result / 已核结果 |
|---|---|
| L1 | Native Torch and adapted Swift GPTQ 4-bit exports completed on one CUDA GPU. Both persisted artifacts reloaded in BF16 and each produced 151936 finite logits on the same five-token input. / 原生 Torch 与适配 Swift 的 GPTQ 4-bit 导出在单卡 CUDA 完成；两侧持久化产物均以 BF16 重载，并在相同五 token 输入上各产生 151936 个有限 logits。 |
| L2 | Independent native Torch CUDA: mean absolute logit error 0.015472 (limit 0.10), relative L2 0.005839 (limit 0.10), Top-10 overlap 10 (minimum 8). / 独立原生 Torch CUDA：logits 平均绝对差 0.015472（阈值 0.10）、相对 L2 0.005839（阈值 0.10）、Top-10 重合 10（下限 8）。 |
| L3 | Export-only workflow; training state and resume do not apply. / 仅导出；训练状态与恢复不适用。 |
| Legacy workflow L4 / 旧工作流 L4 | Public `swift export` retained `--quant_method gptq --quant_bits 4 --quant_n_samples 256 --quant_batch_size 1 --max_length 2048`; the persisted artifact and separate reload passed. Public performance was not measured. / 公开 `swift export` 保留上述原配方量化参数；持久化产物及独立重载通过。公开性能未测。 |

An earlier post-export disk-quota failure and a separate FP16 reload diagnostic failure remain in the original private record. FP16 was not this export's acceptance precision. Other fixed-link scripts and whole-row support are unverified; this result must not be counted as a full quantization-row pass. Raw logs, machine details and internal run identifiers remain outside this repository.

此前导出后的磁盘配额失败及另行 FP16 重载诊断失败保留在仓外原件；FP16 不是本次导出的验收精度。固定链接内其他脚本和整行仍未全部验证，不能据此登记量化整行通过。原始日志、机器细节和内部运行标识不进入本仓。
