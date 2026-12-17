# NEFT / NEFT-LoRA configured CUDA functional acceptance

[中文](c-neft-cuda-20261208.md) · [English](c-neft-cuda-20261208.en.md)

Pinned MS-Swift 4.5.2 ff512877. Each native and candidate step used one RTX 4090. Both originals passed setup/call/teardown; all original comparison operands were cuda:0 and Jittor fallback remained zero.

The explicit fixture places original models, inputs, prepared and reloaded adapters on CUDA. Original model IDs, precision, NEFT/LoRA algorithms and assertions are unchanged; exact frozen BERT/StructBERT assets were reused. Each original runs in its own process. This is paired L1 functional evidence including original within-backend numerical assertions. Independent raw cross-backend output parity is not established; no optimizer/training/resume or L4 performance result is claimed. The full group C goal remains open.

| node ID | PyTorch Step | Jittor Step | allclose / isclose per backend |
|---|---|---|---|
| `tests/tuners/test_neft.py::TestNEFT::test_neft` | 247008.0 | 247018.0 | 2 / 398 |
| `tests/tuners/test_neft.py::TestNEFT::test_neft_lora` | 247008.1 | 247018.1 | 5 / 72 |

Jittor actual source `54ebc4811be472db3816185bb03e17cae02b9b05`; declared recipe source `2656f4954c50a72e751c86ab014083036d97bcd0`. Actual source is checked by the Slurm HEAD guard and loaded shim path; the recipe field alone is not actual-source proof. This does not establish current default-pin acceptance.

[Evidence / 证据](c-neft-cuda-20261208.json) · [CUDA fixture / 设备夹具](../../tools/unit_neft_cuda/run_gpu_fixture.py).
