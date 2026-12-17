# Extra state: two original classifier CUDA L2 passes

[中文](c-extra-state2-l2-cuda-20261208.md) · [English](c-extra-state2-l2-cuda-20261208.en.md)

Independent native PyTorch 248474.0/.1 on qh04 and Jittor 248865.3/.4 on qh06 each use one RTX 4090. Both official originals pass setup/call/teardown; original compared operands are cuda:0 float32 and candidate fallback stays zero. Both original 2×768 classifier operands are captured independently: shape and precision match, all values are finite and equal to 2, and cross-backend array_equal passes exactly. NPZ hashes and original report/trace hashes are retained in the evidence.

This establishes L2 only for the original classifier save/reload assertions. There is no model forward, loss, backward, optimizer or training-resume trajectory in these originals, so gradient/training L3 is inapplicable. They have no performance threshold, so L4 is inapplicable. Original CPU safetensors serialization and module offload remain unchanged. It does not certify full-model output or GPU-only file I/O.

Actual candidate source is 1da1b1c5e1b572493fd71e52b61f7ff863c2e98a, distinct from declared recipe 2656f4954c50a72e751c86ab014083036d97bcd0. Default-pin acceptance and complete C-goal closure remain open. Prior L1 evidence is reused; this batch adds two applicable L2 results without double-counting L1. ViT numerical acceptance remains open.

- `tests/tuners/test_extra_state_dict.py::TestExtraStateDict::test_swift_extra_state_dict`
- `tests/tuners/test_extra_state_dict.py::TestExtraStateDict::test_swift_modules_to_save`

[Evidence / 证据](c-extra-state2-l2-cuda-20261208.json) · [Capture](../../tools/unit_extra_state_cuda_l2/run_extra_state_l2_fixture.py) · [Comparison](../../tools/unit_extra_state_cuda_l2/compare_extra_state_l2.py).
