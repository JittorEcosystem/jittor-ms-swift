# MiniCPM-V-4.6 单卡 CUDA 复现

在一张已分配的 RTX 4090 上运行固定版本的 MS-Swift MiniCPM-V 示例。入口使用官方 BF16 LoRA 配方和手写 LaTeX OCR 子集，训练一轮。训练和评估批量均为 1，梯度累积 16 步，最大长度为 2,048 token，DataLoader 使用 4 个 worker。

- 将 `SWIFT_SOURCE` 设为干净的 MS-Swift 源码目录，提交为 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。
- 将 `MINI_MODEL_DIR` 设为 `OpenBMB/MiniCPM-V-4.6` 快照。入口按照 `model.sha256` 校验模型和配置。将 `MODELSCOPE_CACHE` 指向 `AI-ModelScope/LaTeX_OCR:human_handwrite#20000` 的缓存。
- 每次运行设置 `MINI_PYTHON` 和 `MINI_OUTPUT`，分别指向后端的 Python 和仓库外的新建结果目录，使用绝对路径。使用 Transformers 5.7.0、PEFT 0.18.1、tokenizers 0.22.2 和 huggingface-hub 1.5.0。原生环境使用 PyTorch 2.11.0+cu130 和 TorchVision 0.26.0+cu130。
- Jittor 环境安装 [stage_runtime.py](../task_qwen3_vl_cuda/stage_runtime.py) 校验的 Jittor 和 jittor-compat 版本。将 `CUDA_HOME` 设为 CUDA 13 工具链目录，`MINI_CUDA_RUNTIME_LIB` 设为 CUDA 运行时库目录，`JITTOR_FLASH_ATTN_JITTOR_SRC` 设为带 CUTLASS 子模块的 FlashAttention 源码目录。入口核对两个仓库的提交，并在临时目录准备兼容层。

```bash
MINI_PYTHON="$NATIVE_PYTHON" MINI_OUTPUT="$NATIVE_RESULT" tools/task_minicpmv_cuda/run.sh native
MINI_PYTHON="$JITTOR_PYTHON" MINI_OUTPUT="$JITTOR_RESULT" tools/task_minicpmv_cuda/run.sh jittor
python tools/task_minicpmv_cuda/compare.py "$NATIVE_RESULT/trainer_state.json" \
  "$JITTOR_RESULT/trainer_state.json" "$JITTOR_RESULT/training-runtime.json"
```

Jittor 使用 CUDA 13 wheel 运行库和同步 CUDA launch。6144 通道、窗口长度 4 的深度卷积使用 CUDA 切片乘加和 FP32 累加，输出遵循 BF16 自动混合精度。若要续跑，将 `MINI_RESUME_CHECKPOINT` 设为含优化器、调度器和 RNG 状态的 checkpoint 绝对路径。4 个 worker 读取原始样本，由训练线程执行分词和张量拼批。CUDA TorchVision 兼容层对 uint8 张量执行带抗锯齿的 bicubic resize。原始日志和 checkpoint 保存在各自的结果目录。

[官方 MiniCPM-V 示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/minicpmv/train.sh) · [English](README.md)
