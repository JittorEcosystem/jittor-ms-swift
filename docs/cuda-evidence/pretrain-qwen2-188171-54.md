# T04 public Swift pretrain: bounded CUDA validation / 限定验证

Status / 状态：**Validation passed / 验证通过** for the adapted configuration below only. Formal 151-item count unchanged / 正式 151 项计数不变。

| Evidence / 证据 | Result / 结果 |
| --- | --- |
| Slurm | `188171.54`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0` (1m49s) |
| Strict test / 严格测试 | `tools/test_public_swift_pretrain_cuda.py::test_public_swift_pretrain_one_step_cuda_checkpoint_reload`; pytest/JUnit 1 passed, 0 failed, 0 skipped; runner exit 0 |
| Configuration / 配置 | Local Qwen2-0.5B, FP32 LoRA, four local rows, one optimizer step; `loss_scale=all`, 78 full-token labels, `use_logits_to_keep=False` |
| CUDA assertions / CUDA 断言 | Finite nonzero LoRA gradient and update, frozen base unchanged, `checkpoint-1`, fresh-process CUDA:0 reload with nonempty inference, backend fallback `0→0` |
| Runtime identity / 运行身份 | Installed Jittor/compat/Swift combination; Jittor core SHA-256 `c26c91f309fc710f8b0967ad9915ebf21892f924e1c19914aed9493d2cf1b03b`; isolated Swift source commit `3a2aced985c95e396a314ce6b226da49a61ccc82` |
| Raw evidence / 原件 | Terminal receipt SHA-256 `b657c18f032db0309df68925ec88ae96f14074289cd87b09de0d70efe908fa9f`; 36 original file hashes checked; JUnit SHA-256 `acf5cbf5f2908c5945819facf8d343fe5364158d338e601eb5709594a1b3c536`; pytest log SHA-256 `267656aca65f65c95dbd988ffa756f6926d421d63d555a2cf92bbfbd91327c81` |
| Cache / 缓存 | Full JITTOR_HOME 10784→10816 entries, 32 generated JIT files in existing configuration, core unchanged; postflight PASS |

Original larger model, BF16, multi-GPU and remote data were not tested / 原大模型、BF16、多卡和远端数据未覆盖。 Earlier `188171.46` and `.52` failures remain recorded / 原失败记录保留。 This step validated no Jittor source or test delta, so it creates no new `King-Wood-Shen/jittor:cuda` code commit / 本步没有经验证的 Jittor 源码或测试差异，因此没有新的个人 `cuda` 代码提交。
