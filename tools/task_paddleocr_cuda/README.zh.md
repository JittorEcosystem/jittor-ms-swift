# PaddleOCR-VL-1.6 CUDA 复现

在单张 RTX 4090 上运行固定版本的 `examples/models/paddle_ocr/train.sh`，沿用 BF16 LoRA、FlashAttention 2、padding-free 批次和 4 个 DataLoader worker。脚本使用 ModelScope LaTeX OCR 手写子集，共执行 125 次更新。

分别准备原生 PyTorch 和 Jittor Python 环境。两侧都使用 Transformers 5.2.0、PEFT 0.18.1 和固定版本的 MS-Swift。原生侧使用 PyTorch 2.11.0+cu130 和 FlashAttention 2.8.3。Jittor 入口校验已安装的 `jittor` 和 `jittor-compat` 源码提交，通过共用准备工具复制运行时文件，在副本中应用任务补丁，并使用固定版本的官方 FlashAttention 源码和 CUTLASS。

设置 `SWIFT_SOURCE`、`PADDLE_MODEL_DIR` 和 `CUDA_VISIBLE_DEVICES`，分别指向固定的 Swift 工作树、已核验的 PaddleOCR-VL-1.6 快照和调度分配的 GPU。两侧需能读取原 ModelScope 数据集。Jittor 侧还需设置 `CUDA_HOME` 指向 CUDA 13、`PADDLE_CUDA_RUNTIME_LIB` 指向 CUDA 运行时库目录、`JITTOR_FLASH_ATTN_JITTOR_SRC` 指向官方 FlashAttention 源码。

```bash
PADDLE_PYTHON="$NATIVE_PYTHON" PADDLE_OUTPUT="$RESULTS/native" ./run.sh native
PADDLE_PYTHON="$JITTOR_PYTHON" PADDLE_OUTPUT="$RESULTS/jittor" ./run.sh jittor
python compare.py "$NATIVE_TRAINER_STATE" "$JITTOR_TRAINER_STATE"
```

使用仓库外的全新绝对路径保存结果。入口记录环境、训练输出和每秒 GPU 采样。各自输出目录下的末次 checkpoint 包含 trainer state。Jittor 运行回执记录设备、零 fallback 检查及 LoRA 参数的实际更新。Jittor 的 4 个 worker 负责预取原始样本，训练线程执行原编码器和拼批逻辑。
