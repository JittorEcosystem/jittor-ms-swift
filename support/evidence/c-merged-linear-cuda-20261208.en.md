# MergedLinear configured CUDA functional acceptance

[中文](c-merged-linear-cuda-20261208.md) · [English](c-merged-linear-cuda-20261208.en.md)

`tests/tuners/test_merged_linear.py::TestMergedLinear::test_swift_lora_forward`

Fixed MS-Swift 4.5.2 upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. Native PyTorch `246918.0` and Jittor `246919.3` each used one RTX 4090; setup/call/teardown all passed. All four original allclose calls have operands on `cuda:0`; Jittor fallback is 0 → 0.

The device fixture places model, preprocessor outputs and newly injected adapters on CUDA without changing model, precision, algorithm or original assertions. The initial mixed-device failure is retained. Frozen assets use a reviewed offline resolver; the published fixture alone does not reproduce that private environment.

Deactivation restores the original output, active LoRA changes it, reactivation restores the adapted output and merge preserves it under the original atol=1e-4; all other original defaults remain. This publishes L1 functional evidence including those within-backend numerical assertions. Raw cross-framework outputs were not captured; no independent raw-value L2 claim. No training/resume or performance requirement, so no L3/L4 pass claim. Other C nodes and the overall 101-node goal remain open.

Actual Jittor source `1da1b1c5e1b572493fd71e52b61f7ff863c2e98a`; declared integration recipe source `2656f4954c50a72e751c86ab014083036d97bcd0`. Bounded results do not certify current default pins.

[Structured evidence](c-merged-linear-cuda-20261208.json) · [CUDA fixture](../../tools/unit_merged_linear_cuda/run_gpu_fixture.py)
