# T04 Custom Dataset FP16 strict SFT and CUDA adapter reload · 188171.95

**Validation passed / 验证通过** for this bounded original public Swift SFT contract. This is supplemental result 45; the formal baseline remains **41/151**. Earlier failure `188171.92 FAILED86` remains recorded.

| Evidence | Verified result |
| --- | --- |
| Slurm | `188171.95`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0`, elapsed 00:00:42 |
| Original node | `v12_d83_fresh_reload_hot_v25/test_fp16_lora_scaled_backward_v24.py::test_public_sft_fp16_tasklocal_lora_backward_strict_receipt` |
| Strict training | Public `swift sft`; FP16, initial GradScaler 65536, PAIR_B label 0.1, rank 4 / alpha 32 LoRA; finite nonzero gradients in 2 tensors, 181,904 nonzero gradient elements, 2 nonzero optimizer parameter deltas |
| Checkpoint and reload | Adapter checkpoint SHA-256 `3151b93c3e8bd4841e9864dbfd18667078f1132e20b8464fc3627b11aa627c6d`; independent CUDA reload PID 375602, saved adapter weights equal, 2 CUDA adapter parameters and 292 CUDA model parameters |
| JUnit and exits | 1 passed, 0 failed, 0 errors, 0 skipped; SFT, strict assertion, pytest, fresh reload and Slurm exits all 0 |
| Runtime | Original backend fallback calls 0; runtime validation and cache terminal guard PASS; mapped core SHA-256 `6f0c3184d61a0aba902e78c4d7c585b18b7907c1ee72b490ef0747122ff30d93` |
| Cache | 1,883 exact hot files; only the pinned `jittor.lock` changed, with no JIT file add/change/delete |
| Integrity | 56 raw files independently verified by SHA-256; terminal receipt SHA-256 `8901a070f5edf79970745e8b45d26fb993bf3ddfc124fa23b40031a8cdcfdca8` |

Raw evidence: `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/T04-custom-dataset-20261108/diagnostic/run-188171-95-fp16-rootfix-v12-d83-fresh-reload-v24`. This result covers the frozen PAIR_B FP16 configuration and independent CUDA reload. It does not cover other datasets, precisions, scales, devices, model semantic quality, the separately refused v13/094 payload, or full formal 151 acceptance. The faithful correction aligned a lock contract receipt filename with the unchanged strict test command; it did not change Jittor or Swift source.
