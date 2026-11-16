# CUDA GradScaler two optimizers / CUDA 梯度缩放双优化器

Status / 状态：**Validation passed / 验证通过** for the bounded public API node below. Formal 151-item count unchanged / 正式 151 项计数不变。

| Evidence / 证据 | Result / 结果 |
| --- | --- |
| Slurm | `188171.73`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0`, 20 seconds |
| Strict node / 严格节点 | `compat/tests/torch/test_torch_amp_boundaries.py::TestAmpBoundariesCUDA::test_each_optimizer_has_its_own_unscale_and_step_stage`; pytest/JUnit 1 passed, 0 failed, 0 skipped; exit 0 |
| Adapted configuration / 适配配置 | One GradScaler, two independent CUDA SGD optimizers; initial scale 4; scaled gradients 8 and 12; separate unscale and step; expected `p=0.8`, `q=0.7` with relative tolerance 1e-6; duplicate step and post-step unscale errors; scale growth to 16 |
| Fallback gate / 回退门 | Original `@_no_fallbacks` strict node enters `forbid_backend_fallbacks`; completed without fallback exception. |
| Runtime identity / 运行身份 | Isolated Jittor source HEAD `7e53de62178abddc6f3fac0bde04a6a820baff67`; loaded core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8`; installed compat 2.0.2 pinned to same checkout. Swift was installed but unused by this node. |
| Raw evidence / 原件 | Terminal receipt SHA-256 `e7b97dd020c1d5f9f6263d93fa0d5f8141c090929646913ddad8ef0b319bc0f1`; JUnit SHA-256 `c3a5d9b24298245fe5b0ac6faea51956429e6d8aa5ef9aca51609e11448bd02c`; five raw files and 16 new JIT files independently checked. |
| Cache / 缓存 | 7859→7875 entries, 16 same-key incremental JIT files; core unchanged; native lock bytes changed; writer lease released. |

This verifies the stated two-optimizer GradScaler boundary only. It does not cover Swift training, checkpoint serialization, BF16 matmul values, CPU behavior, or multiple GPUs. No new Jittor source delta was validated for a personal `cuda` code commit.
