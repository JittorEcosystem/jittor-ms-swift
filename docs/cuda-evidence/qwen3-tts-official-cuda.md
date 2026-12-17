# Qwen3-TTS 双 RTX 4090 验证

[English](qwen3-tts-official-cuda.en.md) · [复现入口](../../tools/task_qwen3_tts_cuda/README.zh.md)

固定 Swift 提交 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的官方 Qwen3-TTS 示例使用 `Qwen/Qwen3-TTS-12Hz-1.7B-Base`。训练配方为 BF16 全参微调、双卡、每卡批大小 4、梯度累积 1、最大长度 4096、1 轮，使用同一份原生预处理的 832 条官方数据。复测保留 `speaker_test` 和官方合成文本。

<a id="audio-encoding"></a>

## 音频编码

Step `244330.0` 在同一张 RTX 4090 上分别运行原生 PyTorch 和 Jittor 官方 `prepare_data.py`，两边均关闭 cuDNN TF32。**832/832 条**编码形状一致，**757/832 条**完整序列一致，**1,078,929/1,079,328 个 token** 一致（99.963%）。Step `244306.0` 的 8 条分层对照中，关闭 TF32 后编码器输出相对 L2 误差约 `1.46e-5`，9,536 个 codec token 全部一致。

[官方数据准备脚本](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/prepare_data.py)

<a id="full-fine-tuning"></a>

## 全参训练

| 运行 | Slurm Step | 优化器更新 | 最终评估 loss | 最终评估 token 准确率 | 单卡最大显存采样 |
|---|---|---:|---:|---:|---:|
| 原生 PyTorch 2.11.0+cu130 | `244071.0` | 103/103 | 2.41650510 | 69.2810% | 20,008 MiB |
| Jittor CUDA 2.0.2 | `244957.0` | 103/103 | 2.42968750 | 68.4641% | 21,629 MiB |

候选在进程内使用与 Torchrun 分离的 NCCL 握手；禁用线程预取；对跨作业复用的主音频和参考音频路径进行重定位。梯度裁剪采用分块 GPU 范数归约，AdamW 两份动量在更新之间停放于 CPU，更新时送回 GPU。Transformer 的 BF16 训练配置保留，STFT 在 FP32 执行。Step `244869.0` 对照了三次 AdamW 更新，BF16 参数相对 L2 误差约 0.33%。

早期复测中，`244169.0` 在首批次梯度裁剪遇到约 1 GiB 的拼接分配失败；`244202.0` 通过第一次更新，在第二步 SDPA 反向遇到显存不足；`244850.0` 加入动量移驻后完成两步并保存检查点。

[官方训练脚本](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/train.sh)

<a id="checkpoint-synthesis"></a>

## 检查点语音合成

原生 `244071.0` 从自己的 `checkpoint-103` 生成了 238,080 个采样点的 24 kHz WAV（9.92 秒）。Jittor `244957.0` 从自己的 `checkpoint-103` 生成了 **216,960 个采样点、24 kHz、9.04 秒**的 WAV，样本为有限值且输出非静音，SHA-256 为 `5e3350cf0d22ebe08aa9f59c62e196f647efafe248dc3151f4ea7670d6bc96fc`。该作业在 44 分 17 秒后正常退出。

[官方合成脚本](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/infer.py)
