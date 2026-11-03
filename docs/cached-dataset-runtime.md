# 缓存数据集 CUDA 实际运行记录

[中文](cached-dataset-runtime.md) · [English](cached-dataset-runtime.en.md)

## 结论

固定代表配置 `CUDA-19 / 152927` 已完成公开 ms-swift 缓存数据集往返：先用 `swift export --to_cached_dataset true` 生成 HF 缓存，再由 `swift sft --cached_dataset` 读取同一份缓存并执行两步 CUDA LoRA 训练。缓存分支被审计插件确认调用；4 条样本均经 Swift 的 `LazyLLMDataset` 产生非空 `input_ids` 和 `labels`，每条含 4 个监督 token。

本次工作流结果标为 **complete**。该结论只覆盖下列固定配置；支持矩阵仍以官方测试、逐节点硬件轨迹和独立 PyTorch 对照门槛为准，没有把一次 CLI 工作流扩大成整个 ms-swift 的 CUDA 支持声明。

## 代表配置与结果

| 项目 | 实际记录 |
|---|---|
| 下游仓库 | `jittor-ms-swift`；运行安装仓库 SHA `f5c8e713d59e63499fdac6d5bab0bb50813a7f00` |
| 本地交付分支 | `cuda/task-cached-dataset`；提交 `f183038` |
| 官方 ms-swift | 4.5.2；源码提交 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` |
| Jittor / jittor-compat | 2.0.2 / 2.0.2；两者安装身份均指向 VCS 提交 `0a23c2410cf3571e15200466b4caf4019f90d8cf`；1175 / 191 个带哈希 RECORD 文件均核对通过，0 个不匹配 |
| 设备与编译器 | NVIDIA GeForce RTX 4090，SM89；CUDA/nvcc 12.2.140；g++ 11.5.0；CPython 3.11 |
| 安装源码身份 | Swift 的 `cached_dataset.py`、`sft.py`、`utils.py` 安装文件 SHA256 分别为 `53bc638483ccbabdceede2b712c65733171c5c28854009045cb675c58709c44e`、`024ff2ff4e6755a07c30bcc3dd081106816b31fbb30169d9e27125f0b67be7d0`、`3094be26e265bdd672c3e5f4c44a69c5cd6e42d5fa7ccc2a42a39a29aa77fdc5`，三者都与固定源码快照一致 |
| 模型 | 现有本地 Qwen2-0.5B；494.5734M 总参数，540,672 个 LoRA 可训练参数 |
| 数据 | 固定 JSONL 4 行，SHA256 `f38c72953cf933f85bf12abd50d56ed5d7fe1ec13d4a5952c1d2296fec5a65af`；未下载模型或数据 |
| SFT 参数 | FP32；`fp16=false`、`bf16=false`、`gradient_checkpointing=false`；`adamw_torch`；SDPA；LoRA rank 4，目标模块 `q_proj,k_proj,v_proj,o_proj`；batch size 1；学习率 `1e-4`；最多 2 步 |
| 训练结果 | 作业 `152927`，Slurm `COMPLETED 0:0`，耗时 3 分 46 秒；CUDA `cuda:0`；loss `3.827369 → 2.472368`；grad_norm `86.163254`、`76.845062`，均有限；192 个 LoRA 张量发生变化 |

真实缓存目录为 `.../runs/cached-dataset-20261104-a/cache/train`。缓存原始列是 `messages,dataset,lengths`；ms-swift 在 SFT 取样时通过 `LazyLLMDataset` 生成 `input_ids,labels`。因此原始磁盘缓存没有 `input_ids` 列是该公开流程的预期格式。

## 失败边界与修正

| 作业 | 观察 | 分类与处理 |
|---|---|---|
| `152779` | 命令给了 `torch_dtype=float32`，但实际 `args.json` 仍为 `fp16=true`、`gradient_checkpointing=true`、`adamw_torch_fused`；训练日志出现 `grad_norm=nan`，LoRA 参数未变化。 | 配置默认值覆盖了预期精度。正式重验显式关闭 fp16/bf16/checkpointing，并选用普通 AdamW；未把失败尝试计为通过。 |
| `152828` | Slurm `FAILED 1:0`，耗时 0 秒；未生成 SFT 日志。 | 新输出目录 `b` 被误用于缓存目录，实际导出仍在 `a/cache/train`。修正后保持输出写入 `b`、输入读取 `a/cache/train`。 |
| `152927` | 使用修正后的路径和配置完成两步训练及收据校验。 | 固定工作流通过；其余配置仍未验证。 |

## 可复核证据

工作区之外保留完整原始日志和收据：

`/Users/xinshen/Desktop/master2/清华/jittor/artifacts/cuda-adaptation-board/evidence/CUDA-19/attempt-152927/`

其中 `validation-summary.json` 为简洁验收摘要；`public-sft-receipt.json` 记录安装源码哈希、训练步、梯度范数与逐步参数哈希；`cached-dataset-receipt.json` 记录真实 cache 路径、四条 token 化样本及哈希；`args.json` 记录实际运行参数；`sft.log` 和 `slurm.out` 是原始运行输出。归档文件 SHA256 记录在本仓 `support/accepted-configurations.json` 的 `examples/train/cached_dataset.evidence` 中。

## 范围

本条目没有覆盖其他模型、更多数据规模、FP16/BF16、融合优化器、checkpoint 保存/恢复、评估、分布式训练或其他官方缓存数据集脚本。`support/scope.json` 的通用 CUDA 状态保持原样；完整硬件支持声明仍需满足该仓库的官方测试节点、逐节点驻留轨迹及独立 PyTorch 对照验收门槛。
