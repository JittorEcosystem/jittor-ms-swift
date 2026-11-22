# Reward-model GPTQ export and inference: selected CUDA configuration / 奖励模型 GPTQ 导出与推理：选定 CUDA 配置

This bounded result follows the fixed [official `reward_model/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/reward_model/gptq.sh). The tested [Swift revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) and isolated [Jittor implementation](https://github.com/King-Wood-Shen/jittor/commit/31181733bd8e1269986c9890b27f3d625985784d) used the original public InternLM2-1.8B reward weights. Verified local copies of the original Chinese and English Alpaca data supplied 1000 calibration rows each and 1000 Chinese validation rows. Seven tokenizer metadata IDs were corrected in the task-local view after an earlier failure; the literal remote-ID shell command was not run unchanged.

本限定结果对应固定[官方 `reward_model/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/reward_model/gptq.sh)。实测 [Swift 版本](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)和隔离的 [Jittor 实现](https://github.com/King-Wood-Shen/jittor/commit/31181733bd8e1269986c9890b27f3d625985784d)使用原公开 InternLM2-1.8B 奖励模型权重。经核对的原中英 Alpaca 数据本地副本分别提供 1000 行校准数据，中文验证另有 1000 行。此前失败后在任务局部视图修正了七个 tokenizer 元数据 ID；远端 ID 的 shell 命令未原样执行。

| Level / 层级 | Audited result / 已核结果 |
|---|---|
| L1 | Native Torch and adapted Swift GPTQ 4-bit exports, persisted reloads and inference completed on one CUDA GPU. Both sides produced finite reward scores on the same two tokenized texts. / 原生 Torch 与适配 Swift 的 GPTQ 4-bit 导出、持久化重载和推理均在单卡 CUDA 完成；两侧在相同 token 的两条文本上产生有限奖励分数。 |
| L2 | Independent native Torch CUDA: maximum absolute score error 0.000881 (limit 0.08), relative L2 0.013053 (limit 0.02), with identical ranking. / 独立原生 Torch CUDA：分数最大绝对差 0.000881（阈值 0.08）、相对 L2 0.013053（阈值 0.02），排序一致。 |
| L3 | Export and inference only; no training state or resume applies. / 仅导出与推理；训练状态或恢复不适用。 |
| Legacy workflow L4 / 旧工作流 L4 | Public `swift export` retained `--quant_method gptq --quant_bits 4 --max_length 2048`, followed by `swift infer --max_batch_size 16`. The Chinese validation produced 1000 valid result rows. Public performance was not measured. / 公开 `swift export` 保留原量化参数，随后以 `swift infer --max_batch_size 16` 推理；中文验证产出 1000 条有效结果。公开性能未测。 |

Earlier reward-model BNB tokenizer parsing and out-of-range failures remain in the original private record. Other fixed-link scripts and whole-row support are unverified. Raw logs, machine details, internal run identifiers and artifact hashes remain outside this repository.

此前奖励模型 BNB 的 tokenizer 解析及越界失败保留在仓外原件。固定链接内其他脚本和整行仍未全部验证。原始日志、机器细节、内部运行标识与产物哈希不进入本仓。
