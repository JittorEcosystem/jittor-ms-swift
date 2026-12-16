# Group F Qwen2-VL original vision test

Pinned upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, official node `tests/test_align/test_template/test_vision.py::test_qwen2_vl`. The original model, cat image, prompt, caption assertion, and test function were preserved. The task-private Jittor patch Conv3d uses BF16 as in the native run.

| Stage | Original test result | Actual resources |
|---|---|---|
| Independent native PyTorch L1 | Step `271426.0`, cscg-qh07, Slurm COMPLETED 0:0, original JUnit 1 passed, MaxRSS 2,104,748 KiB | One allocated RTX 4090, physical GPU6, peak allocated 5,817,078,272 B |
| Jittor L2 | Step `272723.0`, cscg-qh06, Slurm COMPLETED 0:0, original JUnit 1 passed, MaxRSS 11,643,372 KiB | One allocated RTX 4090, physical GPU7, peak allocated 5,307,652,608 B |

The original test performs vision inference without training or an explicit performance threshold, so L3/L4 do not apply. Original JUnit files, runtime `SLURM_JOB_GPUS`, GPU peaks, and Slurm receipts remain in the Group F worker at `evidence/qwen2vl-native-271426/` and `evidence/qwen2vl-jittor-patch-dtype-272723/`. Acceptance covers only this pinned source, original assets, and recorded runtime. Earlier failures and read-only diagnostics receive no official credit.

[中文](f-qwen2vl-vision-original-cuda-20261217.md)
