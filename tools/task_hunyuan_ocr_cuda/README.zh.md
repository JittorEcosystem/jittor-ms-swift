# Hunyuan-OCR 单张 RTX 4090 复现

用原生 PyTorch 和 Jittor 分别运行一次固定版本的官方 `examples/models/hunyuan_ocr/train.sh`。复现入口校验模型文件，使用官方脚本指定的 Transformers 版本，并保留调度器分配的 GPU。使用官方模型、数据集、LoRA 配置和批量大小，以 4 个 DataLoader worker 运行一轮训练。Jittor 侧的 worker 预取原始样本，张量编码和拼批在训练线程执行。

1. 将 `SWIFT_SOURCE` 指向 MS-Swift 的 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` checkout，将 `HUNYUAN_TRANSFORMERS_SOURCE` 指向 Transformers 的 `82a06db03535c49aa987719ed0746a76093b1ec4` checkout，将 `HUNYUAN_MODEL_DIR` 指向已核验的 `Tencent-Hunyuan/HunyuanOCR` 模型目录。使用绝对路径，并确保官方数据加载器可以访问 LaTeX OCR 数据集。
2. 在两侧安装 MS-Swift 训练依赖、PEFT 0.18.1 和 Tokenizers 0.22.2。原生环境使用 PyTorch 2.11.0+cu130、torchvision 0.26.0+cu130 和 FlashAttention 2.8.3。Jittor 环境使用 [stage_runtime.py](../task_qwen3_vl_cuda/stage_runtime.py) 中固定的提交、CUDA 13，以及 [run.sh](run.sh) 中固定的 FlashAttention 和 Cutlass 子模块。Jittor 侧设置 `CUDA_HOME`、`HUNYUAN_CUDA_RUNTIME_LIB` 和 `JITTOR_FLASH_ATTN_JITTOR_SRC`。
3. 在单卡分配内，将 `HUNYUAN_PYTHON` 指向原生环境 Python，`HUNYUAN_OUTPUT` 指向仓库外尚未创建的绝对路径，运行 `bash tools/task_hunyuan_ocr_cuda/run.sh native`。然后换成 Jittor 环境 Python 和另一个输出路径，运行 `bash tools/task_hunyuan_ocr_cuda/run.sh jittor`。

Jittor 入口把兼容层变更应用到临时目录。冻结视觉编码器在无掩码的 eager attention 路径中沿 query 分块，每个块都读取完整的 key 和 value 序列。运行回执记录 CUDA 设备、优化器更新次数、LoRA 参数变化和 fallback 计数。

执行 `python tools/task_hunyuan_ocr_cuda/compare.py NATIVE/trainer_state.json JITTOR/trainer_state.json JITTOR/training-runtime.json`，核对记录的全部训练和评估步。测量范围是上述单卡训练配置。
