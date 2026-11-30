# PaddleOCR-VL-1.6 单卡 CUDA 验收

单张 RTX 4090 上的官方 `train.sh` 完成 125 次优化器更新、三次评估和末次 checkpoint 保存。PyTorch 作业 `215005` 与 Jittor 作业 `215899` 的 Slurm 状态均为 `COMPLETED 0:0`。Jittor 回执记录到 252 个 LoRA 参数发生实际更新，算子 fallback 为 0。

两侧使用 Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`、PaddleOCR-VL-1.6、LaTeX OCR 手写子集、BF16 LoRA、FlashAttention 2、padding-free、每卡训练和评估批量 16、最大长度 4096 和 4 个 DataLoader worker。训练集 1,987 条，评估集 13 条。Jittor 的 4 个 worker 预取原始样本，训练线程执行原有编码和拼批。

| 指标 | PyTorch | Jittor |
|---|---:|---:|
| 第一更新 loss | 2.836418 | 2.854545 |
| 第一更新梯度范数 | 25.388855 | 24.593288 |
| 投入训练的优化器更新 | 125 | 125 |
| 第 50 步 eval loss / token accuracy | 0.474652 / 85.71% | 0.566327 / 82.40% |
| 第 100 步 eval loss / token accuracy | 0.219148 / 92.09% | 0.213010 / 93.62% |
| 第 125 步 eval loss / token accuracy | 0.200090 / 93.37% | 0.200255 / 93.62% |
| 训练运行时间（秒） | 39.96 | 1021 |
| 每秒采样的显存峰值（MiB） | 5464 | 4651 |

首批固定输入对照复用了相同 token、标签、位置和图像。视觉 72 维 FA2 的同 Q/K/V 原生回放逐值一致。修复文本 FA2 视图交接后，固定批次的 Jittor loss 为 2.836364，PyTorch 为 2.851076，两侧都发布 252 个 LoRA 梯度。正式训练的第 50 步差异保留在对照表中。

范围为所列单卡配置的官方训练流程、任务质量、多步更新和保存。逐张量全梯度验收、独立进程 checkpoint 恢复和同步性能基准未执行。表中训练时间含实际编译和训练开销，显存数据来自 `nvidia-smi` 每秒采样。

[官方训练入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/paddle_ocr/train.sh) · [机器可读回执](paddleocr-vl16-215899.json) · [复现说明](../../tools/task_paddleocr_cuda/README.zh.md) · [运行入口](../../tools/task_paddleocr_cuda/run.sh)
