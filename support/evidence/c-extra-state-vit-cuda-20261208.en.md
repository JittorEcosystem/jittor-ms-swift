# Extra state and ViT: three configured CUDA original passes

[中文](c-extra-state-vit-cuda-20261208.md) · [English](c-extra-state-vit-cuda-20261208.en.md)

Pinned MS-Swift 4.5.2 ff512877. Each step allocated one RTX 4090. Original models, precision, algorithms, source and assertions are retained; setup/call/teardown pass. Original comparison operands are cuda:0 with zero candidate fallback. Extra-state explicitly places models, prepared/reloaded adapters and loaded assertion tensors on CUDA; file serialization explicitly uses CPU. ViT explicitly places models and original forward inputs. Internal original-module offload during ModulesToSaveWrapper construction is not certified GPU-only.

This publishes L1 functional evidence including original within-backend numerical checks. Independent raw cross-backend alignment is not established; no L2 pass is claimed. No training, optimizer or resume L3 is claimed. Originals have no performance requirement; no L4 pass is claimed. Actual Jittor source is `1da1b1c5e1b572493fd71e52b61f7ff863c2e98a`, declared recipe `2656f4954c50a72e751c86ab014083036d97bcd0`; default-pin acceptance is not established. The full C goal remains unfinished.

| node ID | PyTorch Step | Jittor Step | original CUDA comparisons per backend |
|---|---|---|---|
| `tests/tuners/test_extra_state_dict.py::TestExtraStateDict::test_swift_extra_state_dict` | 247416.0 | 247419.3 | 1 |
| `tests/tuners/test_extra_state_dict.py::TestExtraStateDict::test_swift_modules_to_save` | 247416.1 | 247419.4 | 1 |
| `tests/tuners/test_swift_restuning.py::TestSwiftResTuning::test_swift_restuning_vit` | 247329.0 | 247417.3 | 2 |

[Evidence / 证据](c-extra-state-vit-cuda-20261208.json) · [Extra-state fixture](../../tools/unit_extra_state_cuda/run_gpu_fixture.py) · [ViT fixture](../../tools/unit_vit_cuda/run_gpu_fixture.py).
