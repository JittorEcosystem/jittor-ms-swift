# CUDA-13 AdaLoRA：受限 CUDA 配置结果

## 验收范围

- 上游任务：`examples/train/tuners/adalora/train.sh`，ms-swift 4.5.2，commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。
- 模型：Qwen2.5-1.5B-Instruct，revision `3c3787b7c81927cc64ad45dc32ff1c9ce2a5de34`；固定训练样本 6 行，SHA256 `9d08dc91615e0b52ce12442cc2ea6771a1ed38b3881391ab60bd419bda92ee1d`。
- 配置：FP32、batch 1、sequence length 64、AdaLoRA `init_r=4` / `target_r=2` / `alpha=4`、`q_proj` 和 `v_proj`、dropout 0、AdamW (`lr=1e-4`)、gradient accumulation 1、3 steps；TF32 关闭。
- 设备与运行时：NVIDIA RTX 4090、CUDA 13.0、Jittor/compat 2.0.2，核心 commit `e94112cdadc1e73a797519d85ddbde066c2938f9`。候选以独立 native Torch 参考的固定初始状态和输入作比较。
- 执行：Slurm 151750，`cscg-qh04`，`COMPLETED 0:0`，18:04。Swift/PyTorch native 参考 seeds 0/7/19 复用自 job 151350。

## 结果

三个 seed 均完成 3 次 forward、gradient step 与 optimizer update。每个 seed 的 1,182 项配对数值断言均通过，容差 `atol=0.002`、`rtol=0.01`；168 个初始参数逐项精确一致。每个 seed 每步比较 338 项参数、梯度、输出和状态指标。

| Seed | 最大绝对误差：step 0 | step 1 | step 2 | 结果 |
|---:|---:|---:|---:|---|
| 0 | 0.0003128052 | 0.0004634857 | 0.0006294250 | 通过 |
| 7 | 0.0003128052 | 0.0003089905 | 0.0005378723 | 通过 |
| 19 | 0.0003128052 | 0.0003395081 | 0.0003719330 | 通过 |

比较文件 `comparison.json` 的 SHA256 为 `4af781f91c887ed2434b0e5ee58f0897bf1be6455887877cdac566b5c692298f`；本地聚合回执为 `artifacts/cuda-adaptation-board/evidence/CUDA-13/comparison-151750.json`。

## 源码身份与边界

本次运行绑定 downstream integration commit `585e086443e78d61fd0e02167c26ae4f37eff51e`，不是之后的下游分支 HEAD `e7b0559db1e89a611844c256f7e9eeee04f1334c`。运行时采集器七文件 SHA 映射的规范化摘要为 `9d86a3bd50abf530f2709610f8402d52c708185dd970286841f6631eafa716fa`；MS-Swift 的 517 个源文件摘要为 `392af866cc98ec509f8486a2687599b07065fc478724f9d7ec1098167f05499d`。完整来源及候选/参考张量文件 SHA 见 `artifacts/cuda-adaptation-board/evidence/CUDA-13/source-receipt-151750.json`。

当前下游分支的 `support/training-protocol.json` 和 `tools/training/run_adalora_cuda.py` 与被测 585e 快照不同；该后续分支不由本记录推断通过。此记录仅接受所列 585e 来源、模型、FP32 配置、三 seed × 三步及以上比较字段，不代表 AdaLoRA 所有模型、精度、启动方式或完整官方任务矩阵已获 CUDA 支持。官方 task-level scope 保持未验证，页面只登记这项有限配置。
