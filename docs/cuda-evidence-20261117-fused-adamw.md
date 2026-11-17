# 2026-11-17 fused AdamW CUDA 限定验证

状态：**限定验证通过**。此记录仅覆盖安装版 Jittor `fa124604ffbca11ec2236b647d0725621d5b1298` 的 fused AdamW 基础算子，不改变正式任务计数或支持矩阵。

| 项目 | 原始结果 |
| --- | --- |
| Slurm | `188171.44`，cscg-qh13，1 GPU，`COMPLETED 0:0` |
| 测试 | `tests/optim/test_fused_adamw_device_contract.py::test_fused_adamw_double_bias_correction_and_physical_writes` |
| 范围 | FP32、FP16、BF16；每种精度 3 次真实 CUDA 更新，设备指针和设备序号断言 |
| 结果 | JUnit 3 passed、0 failed、0 skipped；pytest/runner/final gate 均退出 0；fallback 0→0 |
| 缓存 | 既有热根，1113 项/1093 文件不变；仅 `jittor.lock` 内容变化 |
| 原件 | 终态收据 SHA-256 `acb14362052e618c4e5fd6c4737f372428a414ee7098e292242b8e91e0ac3866`；JUnit SHA-256 `48a157f169dc02da762637cfb6a5a9ccc5729d67416537961b04943ae727920b` |
| 代码交付 | 个人 `King-Wood-Shen/jittor:cuda` 普通快进提交 `8dee8f5a95cd1900a8aa64eb4d39e774121ae20b`，含 [限定结果记录](https://github.com/King-Wood-Shen/jittor/blob/cuda/docs/results/2026-11-17-fused-adamw-fa124-mixed-dtype-cuda.md) |

交付包 SHA-256：`264847ecf54b6bbb06a9d4a0730f5d10b61816f803c3eaa265bd7d4a00969f6c`；24 项原始工件哈希及运行目录 `SHA256SUMS` 均已核对。历史 `188171.42` runner 失败保留。

未覆盖：合并版 `140ad5c52`、checkpoint/serialization、Swift 训练、分布式执行，以及本仓 `main` 的实际运行。