# 训练插件原配方复现

[English](README.en.md)

在单张 RTX 4090 的分配内运行。为两个原例分别检出其凭证记录的 Swift 和 Jittor 基线，并应用对应的 `swift.patch` 和 `jittor.patch`。将官方模型下载到 `MODEL_DIR`，并为 Phi-4 设置官方 LaTeX OCR 的 `DATASET_DIR`。运行入口会校验脚本、源码差分和资产哈希。

```bash
bash tools/task_train_plugins/run.sh loss-scale native
bash tools/task_train_plugins/run.sh loss-scale jittor
bash tools/task_train_plugins/run.sh phi4-tuner native
bash tools/task_train_plugins/run.sh phi4-tuner jittor
```

每次运行设置一个新的、仓库外的绝对 `RESULT_DIR`，并使用凭证对应的独立 Python 环境。设置 `SWIFT_SOURCE` 和 `MODEL_DIR`。Jittor 运行额外设置 `JITTOR_COMPAT_SOURCE`，Phi-4 运行还需要 `JITTOR_FLASH_ATTN_JITTOR_SRC` 指向已初始化 CUTLASS 子模块的官方 FlashAttention 源码。

从已校验的训练断点恢复时，将 `RESUME_CHECKPOINT` 设置为断点目录的绝对路径。Phi-4 的 Slurm 复测为单卡分配了 120 GiB 主机内存。若节点临时目录由 tmpfs 提供，将资产和已解包的断点计入主机内存预算。

脚本调用原版入口，输出标准日志、退出码和检查点。完整原配方使用 FlashAttention 默认设置。Phi-4 的固定输入配对和续训控制使用 `FLASH_ATTENTION_DETERMINISTIC=1`。默认设置下，两次原生 PyTorch 对照中有 28 个 AdamW 更新张量超出同一门槛。
