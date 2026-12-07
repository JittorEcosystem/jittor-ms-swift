# Qwen3-TTS 双 RTX 4090 复现

[English](README.md)

入口使用固定 Swift 提交 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的官方 `prepare_data.py`、`train.sh` 和 `infer.py`。训练使用原 1.7B Base 模型、BF16 全参、双卡、每卡批大小 4、最大长度 4096、一轮训练和 `speaker_test`。一轮实际包含 103 次优化器更新。

原生 Python 需要 PyTorch 2.11.0 CUDA 13、torchaudio 2.11.0、Transformers 4.57.3、Accelerate 1.12.0、`qwen-tts==0.1.1` 和固定 Swift 所需依赖。Jittor Python 需要相同版本的 Swift 依赖和真实的 TensorBoardX 写入器。将候选 Python 环境外的附加依赖目录用冒号拼接后传给 `TTS_JITTOR_DEPS`。

在同一个双卡租约内分别为两次运行指定新目录。设置 `CUDA_VISIBLE_DEVICES` 为 Slurm 分配的两卡。

```bash
export TTS_SWIFT_SOURCE=/path/to/pinned-swift
export TTS_NATIVE_PYTHON=/path/to/native/bin/python
TTS_OUTPUT=/path/to/results/native bash run.sh native

export CUDA_HOME=/path/to/cuda-13-toolkit
export TTS_JITTOR_PYTHON=/path/to/candidate/bin/python
export TTS_CANDIDATE_SITE=/path/to/fingerprinted/jittor-site
export TTS_NATIVE_PARQUET=/path/to/results/native/tts_data.parquet
TTS_OUTPUT=/path/to/results/jittor bash run.sh jittor
```

`stage_compat.py` 先核对安装树的源码指纹，再复制运行时并在副本中应用补丁。候选使用原生 Torchrun 分发进程、Jittor 执行每个 rank，并为 NCCL 握手使用独立 TCP 端口。候选关闭加载器线程预取，训练批次和数据保持原样。跨作业复用 Parquet 时，入口仅重定位两类音频路径。若原来使用自定义 ModelScope 缓存目录，设置 `TTS_ORIGINAL_MODELSCOPE_CACHE`。

梯度裁剪在 GPU 上按块归约。AdamW 的动量在两步之间存放于主机内存，更新时按参数恢复到 GPU。最终合成直接读取各自的 `checkpoint-103`。为了复核 codec 精度，可在运行官方音频预处理前为两套 Python 设置 `torch.backends.cudnn.allow_tf32 = False`，并在 Jittor 端同时设置 `jt.flags.float32_cudnn_precision = "highest"`。逐样本对照应以音频和文本的唯一键配对。
