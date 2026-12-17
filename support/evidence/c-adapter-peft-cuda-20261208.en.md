# Adapter and PEFT LoRA configured CUDA functional acceptance

[中文](c-adapter-peft-cuda-20261208.md) · [English](c-adapter-peft-cuda-20261208.en.md)

Pinned MS-Swift 4.5.2 ff512877. Each step allocated one RTX 4090 and passed setup/call/teardown. Original comparison operands were cuda:0; Jittor fallback remained 0 to 0.

| Official node ID | PyTorch step | Jittor step | Original assertions per backend |
|---|---|---|---|
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_adapter_forward` | 246938.0 | 246984.3 | 3 allclose calls |
| `tests/tuners/test_peft.py::TestPeft::test_peft_lora_injection` | 246894.1 | 246955.0 | 274 isclose calls |

The fixture explicitly places models and inputs on CUDA, preserving the original models, precision, algorithms and assertions. Adapter evidence does not claim a complete native post-injection parameter trace. The first Jittor PEFT submission failed before execution because parent and child time limits differed; the corrected scheduler script completed. Native PEFT passed independently of a different failing node in its parent job.

This publishes L1 functional results with original within-backend numerical assertions. No independent raw cross-backend L2 parity or L4 performance is claimed. The originals require no training or resume. Actual Jittor source: Adapter 1da1b1c5e1b572493fd71e52b61f7ff863c2e98a; PEFT 54ebc4811be472db3816185bb03e17cae02b9b05. Declared recipe source: 2656f4954c50a72e751c86ab014083036d97bcd0. These bounded configurations do not establish default-pin acceptance. The remaining group C work and full 101-node goal remain open.

[Structured evidence and raw hashes](c-adapter-peft-cuda-20261208.json) · [Adapter fixture](../../tools/unit_adapter_peft_cuda/adapter.py) · [PEFT fixture](../../tools/unit_adapter_peft_cuda/peft.py). Frozen assets and the complete private scheduling environment are not included with these fixtures.
