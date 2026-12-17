# Swift LoRA / Prompt / ResTuner / Side CUDA functional acceptance

[中文](c-swift-forward4-cuda-20261208.md) · [English](c-swift-forward4-cuda-20261208.en.md)

Pinned MS-Swift 4.5.2 ff512877. The explicit CUDA fixture preserves original models, precision, algorithms and assertions. Each step used one RTX 4090; setup/call/teardown and three original allclose assertions passed with cuda:0 operands. Jittor fallback stayed zero.

This publishes L1 functional results. Captured baseline/deactivated values align across frameworks (maximum absolute difference below 4.8e-7). Activated adapter outputs differ by up to 0.4862; adapter initial weights were not synchronized, so these traces do not establish either full L2 acceptance or the underlying cause. A controlled shared-initialization comparison remains open. No training/resume or L4 performance pass is claimed. The complete group C goal remains unfinished.

| node ID | PyTorch Step | Jittor Step |
|---|---|---|
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_forward` | 247033.0 | 247052.3 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_prompt_forward` | 247033.1 | 247052.4 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_restuner_forward` | 247033.2 | 247052.5 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_side_bert` | 247033.3 | 247052.6 |

Jittor actual source `1da1b1c5e1b572493fd71e52b61f7ff863c2e98a`; declared recipe source `2656f4954c50a72e751c86ab014083036d97bcd0`. These results do not establish default-pin acceptance.

[Evidence / 证据](c-swift-forward4-cuda-20261208.json) · [CUDA fixture / 设备夹具](../../tools/unit_swift_forward4_cuda/run_gpu_fixture.py).

Follow-up: the controlled shared-initialization L1/L2 comparison has now passed; this historical mismatch remains unchanged. [Evidence / 证据](c-swift-forward4-l2-cuda-20261208.en.md).
