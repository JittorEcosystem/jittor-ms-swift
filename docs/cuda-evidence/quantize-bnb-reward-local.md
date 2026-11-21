# Reward model BNB quantization / 奖励模型 BNB 量化

This bounded result covers the fixed [official `reward_model/bnb.sh` example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/reward_model/bnb.sh). The original public **Shanghai_AI_Laboratory/internlm2-1_8b-reward** weights were exported with BNB int4 and then used by public Swift inference on the first 1,000 rows of `AI-ModelScope/alpaca-gpt4-data-zh`, with the original `max_batch_size=16`. Tested Swift source was [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); the selected Jittor adaptation was [1b215ccc](https://github.com/King-Wood-Shen/jittor/commit/1b215ccc298b7e634a2d3b7e2756b5558fba791f).

本限定结果对应固定版本[官方 `reward_model/bnb.sh` 示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/reward_model/bnb.sh)。使用原始公开 **Shanghai_AI_Laboratory/internlm2-1_8b-reward** 权重导出 BNB int4，再由公开 Swift 推理处理 `AI-ModelScope/alpaca-gpt4-data-zh` 前 1,000 行，保留原 `max_batch_size=16`。实测 Swift 源码为 [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，选定 Jittor 适配为 [1b215ccc](https://github.com/King-Wood-Shen/jittor/commit/1b215ccc298b7e634a2d3b7e2756b5558fba791f)。

| Level / 层级 | Audited bounded result / 已核限定结果 |
|---|---|
| L1 | Native Torch and adapted BNB NF4 artifacts both reloaded on one NVIDIA CUDA GPU; 120 Linear4bit modules produced finite reward scores, with zero detected fallback. / 原生 Torch 与适配侧 BNB NF4 产物均在单卡 CUDA 重载；120 个 Linear4bit 模块产生有限奖励分数，未检测到回退。 |
| L2 | Independent native Torch/BitsAndBytes CUDA used the same two frozen Chinese texts. Maximum absolute score difference was `0.000434` (limit `0.08`), relative L2 `0.002523` (limit `0.02`), with unchanged ranking. / 独立原生 Torch/BitsAndBytes CUDA 使用相同两条固定中文文本；分数最大绝对差 `0.000434`（阈值 `0.08`）、相对 L2 `0.002523`（阈值 `0.02`），排序一致。 |
| L3 | Not applicable: this export and inference example has no training state. / 本例仅导出与推理，没有训练状态，不适用。 |
| L4 | Public `swift infer` produced exactly 1,000 valid JSONL rows on the specified dataset and batch limit; the process exited zero. / 公开 `swift infer` 按指定数据集和批大小产出恰好 1,000 条有效 JSONL，进程退出 0。 |

The selected export and independent numerical checks succeeded before a first public inference attempt failed on special-token IDs beyond the model embedding range. A subsequent task-local derived tokenizer mapped seven reward special tokens to the original reserved IDs; model weights were unchanged. The corrected public inference succeeded. The prior tokenizer parse and out-of-range failures remain in the original private record. Local complete copies of the public model and dataset, explicit model type and template, and the derived tokenizer path replaced remote IDs, so the shell file was not executed literally.

选定导出和独立数值对照先通过；首次公开推理因特殊 token ID 越过模型 embedding 范围而失败。后续任务局部派生 tokenizer 将七个奖励特殊 token 映射到原保留 ID，模型权重未改，公开推理随之通过。更早的 tokenizer 解析失败和越界失败均保留在仓外原件。本地完整公开模型及数据副本、显式模型类型和模板、派生 tokenizer 路径替代了远端 ID，因此没有逐字执行 shell 文件。

The linked quantization directory contains 18 official scripts. This result covers only `reward_model/bnb.sh`; together with the existing `bnb.sh` and `bert/bnb.sh` bounded records, three distinct scripts have selected evidence and the other 15 remain unverified. The feature row remains **partially verified**. Raw logs, machine paths, job identifiers and artifact hashes are retained outside the public repository.

支持表链接的量化目录含 18 个官方脚本。本结果仅覆盖 `reward_model/bnb.sh`；连同已有的 `bnb.sh` 和 `bert/bnb.sh` 限定记录，三个不同脚本有选定证据，另 15 个仍未验证。功能行保持**部分验证**。原始日志、机器路径、作业编号和产物哈希均留在公开仓库之外。
