# CUDA-01：固定 FULL SFT 协议验收

[English](CUDA-01.en.md)

2026-11-03，固定协议已通过，等待总控复核。本记录不修改支持矩阵。

- 测量下游提交：`08f2f16bd9859d438d79567e0bf51ecc20c76251`；远端 main 核对为 `01c549c6adc342a7a516b8a9395da4ddd457148c`。
- Jittor/compat：`0a23c2410cf3571e15200466b4caf4019f90d8cf`，独立候选环境，真实 VCS/PEP610 和完整 RECORD；Swift 4.5.2：`ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。
- 入口：原样运行 `tools/run_training_protocol.py --device cuda`，独立 PyTorch 2.11.0 CUDA 参考与 Jittor 候选；候选的真实 Torch CPU 分发只提供元数据/头文件。
- 配置：tiny Llama，hidden=32、intermediate=64、1 层、4 注意力头、2 KV 头、vocab=64；FP32 FULL，全部 12 个参数（13,408 个元素）可训练；种子 0/7/19 各 3 次 SGD 更新，学习率 0.001，batch=1，accumulation=1；TF32 与 cuDNN benchmark 关闭。
- 门槛：保持原协议 `atol=0.002, rtol=0.01`，全部初始权重精确相同；逐步 logits/loss、全部参数梯度、嵌入中间梯度和参数轨迹通过。整数输入梯度不适用，None/零/NaN/Inf 掩码、实际 CUDA 驻留、零 fallback 和输入扰动守卫均通过。

| 种子 | 比较字段数 | 最大绝对误差 | 最大 scaled relative 误差 |
|---|---:|---:|---:|
| 0 | 94 | 1.7881393433e-7 | 4.2468336741e-8 |
| 7 | 94 | 4.7683715820e-7 | 1.1462491233e-7 |
| 19 | 94 | 4.7683715820e-7 | 1.1470658915e-7 |

训练作业 `150407`：s1 / cscg-qh04 / RTX 4090，1 GPU、4 CPU、32 GiB、55 分钟上限，实际 13:59，COMPLETED 0:0；原测试 `1 passed in 836.32s`。汇总作业 `150426`：同节点，调用原 `compare_pair`，COMPLETED 0:0，7 秒。首次 JIT 在候选真实三步结束后释放；作业结束后已释放配额。

远端原始证据：`/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-01/output/protocol-150407/`。保留独立环境以供完整收据复核。当地副本：`artifacts/cuda-adaptation-board/evidence/CUDA-01/`（在总工作区、仓库外），包含六份 JSON/NPZ、checkpoint、输入数据、Trainer 日志、运行脚本及逐项比较 JSON。

- `protocol-150407.tar.gz` SHA256：`c68765d854bb495f8cf1530627471e0f36fbeb901c7036ef4992c1edd91098b3`
- `CUDA-01-comparison.json` SHA256：`82bb6621d3d708ece1eee3fb115acd8eb212b217910be1a2cb0dc52c14c1418b`

验收范围为本 tiny Llama FULL SFT 的有界 L2 与三步 L3 参数/损失轨迹。SGD 无动量状态；未声明 checkpoint 恢复、性能、大模型 BF16、全部官方 FULL 配置或全库支持。

交付检查：真实 Python 3.11、Slurm 作业 `150429` 上原固定代码的 157 项纯 host 契约检查全部通过（15.15 秒），本地 wheel/sdist 构建及 `tools/check_package.py` 包边界检查通过。本地旧名 `host311` 环境实际为 Python 3.12，首次 host 检查因 provisioner 的 3.11 前置条件出现 1 项失败，原日志保留；未修改版本守卫。
