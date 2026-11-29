# Qwen3-VL 4090 训练复现

[English](README.md)

使用 Linux、CUDA 13.0、Python 3.11 和 DeepSpeed 0.18.9。`mixed` 需要两张 RTX 4090，`zero3` 需要四张。分别准备原生和候选环境。固定 MS-Swift 源码，安装 PEFT、Accelerate 和示例依赖。`mixed` 使用 Transformers 4.57.6，`zero3` 使用 5.2.0，并需要 Liger。启动时会核对 Liger 实现哈希。

运行前将以下变量设为绝对路径。

| 变量 | 用途 |
|---|---|
| `SWIFT_SOURCE` | 固定提交 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的干净源码 |
| `MODEL_DIR` | Qwen3-VL-4B-Instruct 或 Qwen3-VL-30B-A3B-Instruct 原公开权重快照 |
| `TRAIN_CACHE` | ModelScope 与 Hugging Face 缓存，含原数据和 mixed 所需的 VideoChatGPT 视频 |
| `CUDA_HOME` | CUDA 13.0 工具链路径 |
| `RESULT_DIR` | 每次运行单独指定的仓外新目录 |
| `PYTHON` | 对应环境的 Python 可执行文件 |

原生环境使用 PyTorch 2.11.0+cu130 与 FlashAttention 2.8.3。原生入口沿用历史 PyTorch 回执的 worker 配置。候选环境按 `stage_runtime.py` 固定的提交安装 Jittor 和 jittor-compat，设置 `NCCL_ROOT` 指向 NCCL 头文件和库，并将 `JITTOR_FLASH_ATTN_JITTOR_SRC` 指向含 CUTLASS 的官方 CUDA 源码。用 `CUDA_VISIBLE_DEVICES` 指定所需 GPU。候选训练使用 0 个 DataLoader worker，预处理进程屏蔽 GPU。

```bash
tools/task_qwen3_vl_cuda/run.sh mixed native
tools/task_qwen3_vl_cuda/run.sh mixed candidate
tools/task_qwen3_vl_cuda/run.sh zero3 native
tools/task_qwen3_vl_cuda/run.sh zero3 candidate
```

入口在当前分配内运行，补丁应用于 `TMPDIR` 的临时副本。原始 Swift 源码和模型快照作为只读输入。运行后核对 `training.log`、临时 Jittor 缓存里的 rank 日志以及 `RESULT_DIR/output` 下的最终检查点。mixed 候选从第 10 步记录逐步梯度范数，超过 8 或出现非有限值时保存该次更新的输入。

源码与 GPU 验收范围见[验证记录](../../docs/validation.md#examples-models-qwen3-vl)。
