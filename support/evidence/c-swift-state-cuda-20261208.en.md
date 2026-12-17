# Swift serialization and reload: five configured CUDA originals

[中文](c-swift-state-cuda-20261208.md) · [English](c-swift-state-cuda-20261208.en.md)

Pinned MS-Swift 4.5.2 ff512877. Both independent backends passed setup/call/teardown with one RTX 4090 per step. Models and prepared/reloaded adapters were on cuda:0; Jittor fallback stayed zero. The fixture retains original source, models, precision, algorithms and assertions.

This publishes five L1 functional results. FP32 injection has 73 original CUDA comparison calls; successful PEFT conversion has 432. No independent raw cross-backend L2 parity is claimed. The mix/param cases have no numerical assertions; their original except block also catches their own assertTrue(False), so passing does not independently prove conversion rejection. No L3 training/resume or L4 performance result is claimed.

BF16 injection failed its first original post-reload allclose on candidate step 247109.4 and remains open. Multi-adapter switching remains open pending proper meta support. The seven-node fixture is published for review; only the five rows below have paired acceptance in this record.

| node ID | PyTorch Step | Jittor Step |
|---|---|---|
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_injection` | 247100.0 | 247109.3 |
| `tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_mix` | 247100.2 | 247110.3 |
| `tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_param` | 247100.3 | 247110.4 |
| `tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_ok` | 247100.4 | 247110.5 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_multiple_adapters` | 247100.5 | 247308.3 |

Jittor source `1da1b1c5e1b572493fd71e52b61f7ff863c2e98a`; declared recipe `2656f4954c50a72e751c86ab014083036d97bcd0`. Default-pin acceptance and the complete group C goal remain unproven.

[Evidence / 证据](c-swift-state-cuda-20261208.json) · [CUDA fixture / 设备夹具](../../tools/unit_swift_state_cuda/run_gpu_fixture.py).
