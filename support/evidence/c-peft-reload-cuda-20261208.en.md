# PEFT reload, AdaLoRA and dtype: three configured CUDA original passes

[中文](c-peft-reload-cuda-20261208.md) · [English](c-peft-reload-cuda-20261208.en.md)

Pinned MS-Swift 4.5.2 ff512877. Each native and candidate step allocated one RTX 4090. All original setup/call/teardown phases pass; original isclose operands are cuda:0 and candidate fallback stays zero. Explicit Sbert construction, prepare/reload and PeftModel reload CUDA placement retain original source, model, precision, algorithm and assertions. Each node runs in a fresh process, isolating the original global PeftConfigMixin modification.

This publishes L1 functional evidence including original within-backend numerical and dtype assertions. No independent raw cross-backend value parity or optimizer/training/resume acceptance is claimed. The originals request no performance; no L4 pass is claimed. The earlier native launch failure before argument parsing completion is retained and never counted. The full C GPU goal remains unfinished.

| node ID | PyTorch Step | Jittor Step | original CUDA isclose per backend |
|---|---|---|---|
| `tests/tuners/test_peft.py::TestPeft::test_lora_reload_by_peft` | 247099.0 | 247122.0 | 72 |
| `tests/tuners/test_peft.py::TestPeft::test_peft_adalora_injection` | 247099.1 | 247122.1 | 346 |
| `tests/tuners/test_peft.py::TestPeft::test_peft_lora_dtype` | 247099.2 | 247122.2 | 274 |

Jittor actual source `54ebc4811be472db3816185bb03e17cae02b9b05`; declared recipe `2656f4954c50a72e751c86ab014083036d97bcd0`. The first candidate step includes first import/core compilation and the first formal original; it is not a separate preflight. Default-pin acceptance is not established.

[Evidence / 证据](c-peft-reload-cuda-20261208.json) · [CUDA fixture / 设备夹具](../../tools/unit_peft3_cuda/run_gpu_fixture.py).
