# Hunyuan-OCR 单卡 CUDA 验收

固定版本的官方训练脚本在单张 RTX 4090 上完成一轮训练。PyTorch 和 Jittor 的 Slurm 作业分别为 `216124` / `216655`，均以 `COMPLETED 0:0` 结束。两侧各完成 1,250 次优化器更新、25 次评估，并保存末次 checkpoint。Jittor 回执记录到 336 个 LoRA 参数发生实际更新，fallback 为 0。

两侧都使用 `Tencent-Hunyuan/HunyuanOCR`、官方 LaTeX OCR 手写子集、BF16 LoRA、eager attention，冻结视觉编码器与对齐层。训练和评估批量均为 4，梯度累积为 4，最大长度为 4,096，保留 4 个 DataLoader worker。训练集有 19,987 条，评估集有 13 条。Jittor 侧由 worker 预取原始样本，训练线程执行张量编码和拼批。两侧核验了相同的模型分片与配置文件哈希。

| 评估步数 | PyTorch loss / token accuracy | Jittor loss / token accuracy |
|---:|---:|---:|
| 50 | 0.483186 / 81.49% | 0.490433 / 82.26% |
| 250 | 0.225739 / 91.52% | 0.208655 / 93.32% |
| 500 | 0.192702 / 93.06% | 0.200431 / 93.83% |
| 750 | 0.226412 / 92.80% | 0.176520 / 94.09% |
| 1,000 | 0.219711 / 93.06% | 0.180254 / 94.09% |
| 1,250 | 0.231417 / 92.80% | 0.177356 / 93.32% |

固定 CUDA 批次采用相同的 497 token 损失归一化。PyTorch 和 Jittor 的 loss 为 0.20224200 和 0.20221329，梯度范数分别为 1.27380292 和 1.29495689，两侧各有 336 个 LoRA 张量获得梯度。CUDA 双轴 bicubic 插值的输出和输入梯度通过独立 PyTorch 对照。冻结视觉编码器的 eager attention 沿 query 分块以限制临时显存分配。

验收覆盖上述单卡训练配置。逐张量的模型梯度值、独立进程恢复 checkpoint 和同步性能未测。

[官方训练脚本](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/hunyuan_ocr/train.sh) · [机器可读回执](hunyuan-ocr-216655.json) · [复现说明](../../tools/task_hunyuan_ocr_cuda/README.zh.md) · [运行入口](../../tools/task_hunyuan_ocr_cuda/run.sh)
