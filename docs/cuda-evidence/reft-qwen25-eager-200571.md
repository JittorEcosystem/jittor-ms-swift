# ReFT 的 Qwen2.5-7B CUDA 验收 / ReFT Qwen2.5-7B CUDA validation

官方 ReFT 脚本在 s1 的单张 RTX 4090 上跑完一轮 BF16 训练。模型为 Qwen2.5-7B-Instruct，模型快照为 `077a6aff06a7d75066ecc3abe12ce0d673873603`。训练使用 `swift/self-cognition#1000`、全部 28 层 LoReFT 干预以及 rank 4。原生 PyTorch 2.11.0+cu130 与 Jittor 使用相同的局部模型快照、数据顺序、eager attention 和单进程数据读取。 [固定版本的官方训练脚本](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft/train.sh)

The official script completed one BF16 epoch on one RTX 4090 in the s1 partition. It used the Qwen2.5-7B-Instruct snapshot `077a6aff06a7d75066ecc3abe12ce0d673873603`, the original `swift/self-cognition#1000` dataset and all 28 rank-4 LoReFT interventions. Native PyTorch 2.11.0+cu130 and Jittor used the same local model snapshot, sample order, eager attention and serial data loading. [Pinned official training script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft/train.sh)

| 验收 / Check | 结果 / Result |
| --- | --- |
| SiLU CUDA 前向和反向 / SiLU CUDA forward and backward | 33,858 个 BF16 输入和梯度逐位匹配 / 33,858 BF16 outputs and gradients matched exactly |
| 原始 16 微批首个更新 / First update with 16 original microbatches | `200565.0`, `COMPLETED 0:0`; 0.006594 gradient relative L2, 0.097868 update relative L2, both below 0.10 |
| 完整一轮 / Full epoch | `200571.0`, `COMPLETED 0:0`; 1,000 microbatches, 63 updates, 0.003203601 maximum absolute loss difference |
| 重载与生成 / Checkpoint reload and generation | `checkpoint-63`; all 28 effective rotation tensors matched their checkpoint values and the generated response matched native PyTorch |
| 公共算子回归 / Public operator regressions | `200643.0`, `COMPLETED 0:0`; 7 CUDA SiLU tests and independent CUDA cross-entropy autocast forward and backward |

完整轮次逐批验收核对输入 token、标签、attention mask 和更新位置。CUDA fallback 策略为 error，训练探针核查 fallback 计数为零。此前默认 attention 路径在第 5 微批触发显存不足，记录在 `200567.0` 和 `200570.0`。所列结果适用于实跑的任务候选运行时。

The epoch audit matched input IDs, labels, attention masks and optimizer steps for every microbatch. CUDA fallback policy was error and the training probe observed zero fallbacks. The original default attention path exhausted GPU memory on microbatch five in Steps `200567.0` and `200570.0`. The results cover the tested candidate runtime.

| 证据 / Evidence | SHA-256 |
| --- | --- |
| 首个更新对照 / First update comparison | `e502f38c92e30e19abb5bddb0ab039a3cc6a209ccc45a2b048a06e9f48800367` |
| 原生参考回执 / Native reference receipt | `d0126b238364652cf8c70e4f710876886d2baed5082a487f4626e4476ef9781b` |
| 完整轮次对照 / Full epoch comparison | `bc8a69b3cc26b95a394c26630e955f3605a56cbbf38df3c2b403e71666a7f056` |
| Jittor 微批记录 / Jittor microbatch records | `ecc99abad2f774417800e769c5044c0d80f125964bbccb016ca7d1ce60169359` |
| 检查点加载和生成记录 / Reload and generation log | `85772a7a07eb65cfb8082dcac17e939f9e6a786b1b7db18327a86274c381e2f2` |
| 28 个干预文件清单 / Manifest of 28 intervention files | `1883d979c9e0bc82b71af32dc2cc936da472e85ac4d36c8a2993dea78361cbe4` |

[运行插件和比较工具](reft-qwen25-eager-200571/)随证据发布。Python 插件与该 Step 的冻结源码逐字节一致。两个 `swift` 包装器仅将模型路径和解释器改为环境变量 `REFT_MODEL_DIR`、`REFT_RUN_PYTHON`，并从包装器目录定位插件。原始运行还依赖任务的 Swift 迁移环境和外部数据。运行材料不包含模型、数据、原生初始化夹具或集群日志。

The [run plugins and comparison tools](reft-qwen25-eager-200571/) accompany this record. The Python plugins match the frozen step sources byte for byte. The two `swift` wrappers resolve plugins relative to their directory and accept the model path and interpreter through `REFT_MODEL_DIR` and `REFT_RUN_PYTHON`. The original run also used a task-specific Swift migration environment and external assets. These materials omit weights, datasets, the native initialization fixture and cluster logs.
