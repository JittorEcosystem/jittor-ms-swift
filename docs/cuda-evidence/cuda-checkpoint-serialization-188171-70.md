# CUDA portable checkpoint roundtrip / CUDA 可移植检查点往返

Status / 状态：**Validation passed / 验证通过** for the bounded standalone case below. Formal 151-item count unchanged / 正式 151 项计数不变。

| Evidence / 证据 | Result / 结果 |
| --- | --- |
| Slurm | `188171.70`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0`, 7 seconds |
| Strict node / 严格节点 | `test_cuda_checkpoint_roundtrip.py::test_cuda_portable_checkpoint_preserves_dtype_values_and_device_fresh_process`; pytest/JUnit 1 passed, 0 failed, 0 skipped; exit 0 |
| Adapted configuration / 适配配置 | Small local FP16, FP64 and INT64 CUDA tensors with values `[0,1,-2,3]`; public `torch.save`, fresh-process `torch.load(map_location="cuda:0")` |
| Assertions / 断言 | Exact dtype and values, parent and child CUDA residency and device count 1, checkpoint SHA identical before/after child, backend fallback delta 0 in both processes under `forbid_backend_fallbacks` |
| Runtime identity / 运行身份 | Isolated Jittor source HEAD `7e53de62178abddc6f3fac0bde04a6a820baff67`, dirty diff SHA-256 `39df5225d763ca1cf8de67cdb26fc23497431dc180b368e955d0efe87706c2a9`; core SHA-256 `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8`. Installed compat 2.0.2 points to the same source; Swift 4.5.2 was installed but not used by this node. |
| Raw evidence / 原件 | Terminal receipt SHA-256 `0051c40e1672e41bbb40bb49758602f525c055426c4ac24f4b1f11e1660e6a9e`; JUnit SHA-256 `432f15e9a1831c99354af7d139dcd62562745e8c33aebba8e4362cb6995c43d0`; four raw files independently checked. |
| Cache / 缓存 | 7859→7859 files; no new JIT signatures; core unchanged; only native `jittor.lock` bytes changed; writer released. |

The checkpoint and fresh-child JSON lived in a compute-local pytest temporary directory. The strict test checked their content and hash, but no separate persistent hashes of those temporary files are claimed. This does not cover merged `140ad5c` source, Swift trainer/model checkpoints, distributed checkpoints, other dtypes/devices, or performance. No new Jittor code delta was validated for a personal `cuda` code commit.
