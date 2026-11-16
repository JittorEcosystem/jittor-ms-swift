# BF16 AMP matmul CUDA boundary / BF16 AMP 矩阵乘法 CUDA 边界

Status / 状态：**Validation passed / 验证通过** for the bounded case below. Formal 151-item count unchanged / 正式 151 项计数不变。

| Evidence / 证据 | Result / 结果 |
| --- | --- |
| Slurm | `188171.66`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0`, 15 seconds |
| Strict node / 严格节点 | `compat/tests/torch/test_torch_amp_boundaries.py::TestAmpBoundariesCUDA::test_all_fp32_matmul_really_uses_bfloat16_in_forward_and_backward`; pytest/JUnit 1 passed, 0 failed, 0 skipped; exit 0 |
| Adapted configuration / 适配配置 | 2×2 FP32 input and identity weight under BF16 autocast; BF16 CUDA output exactly 99840; FP32 CUDA resident gradients exactly 1 and 199680 |
| Fallback gate / 回退门 | `forbid_backend_fallbacks` context and final sync completed without fallback exception. This is a strict gate result, not an independent telemetry count. |
| Runtime identity / 运行身份 | Isolated Jittor source HEAD `7e53de62178abddc6f3fac0bde04a6a820baff67`, dirty diff SHA-256 `39df5225d763ca1cf8de67cdb26fc23497431dc180b368e955d0efe87706c2a9`; loaded core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8` |
| Raw evidence / 原件 | Terminal receipt SHA-256 `6c4930eed99f746b96732988c23fc92eda23f8cf7ed041a5aeec514a799a072a`; JUnit SHA-256 `d9b11693781d4c8073d026178c5e1dbf4fa43b97c9f86237a145d3cf6b13690a`. Four raw files and eight new JIT files independently checked against receipt hashes. |
| Cache / 缓存 | Same CUDA17 key, 7851→7859 files; two incremental JIT signatures, core unchanged, writer lease released. |

This verifies the stated numerical boundary only. It does not cover merged `140ad5c` source, serialization, FP16, optimizer steps, model training, or other shapes/dtypes/devices. Earlier `188171.62` pre-pytest failure remains recorded. No Jittor code delta was validated for a personal `cuda` code commit.
