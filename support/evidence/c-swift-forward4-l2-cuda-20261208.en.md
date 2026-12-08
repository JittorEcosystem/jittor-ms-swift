# Four Swift CUDA forward originals: controlled independent numerical acceptance

[中文](c-swift-forward4-l2-cuda-20261208.md) · [English](c-swift-forward4-l2-cuda-20261208.en.md)

Pinned MS-Swift 4.5.2 ff512877. Native PyTorch captures the actual initial trainable adapter parameters once at the prepared-model boundary. Jittor replays the same named, shaped and typed parameters before its first adapted forward. Each case uses the same frozen StructBERT model/tokenizer assets, original precision, algorithm, values and assertions, with explicit model/input/adapter CUDA placement. The random initialization is shared for this controlled comparison; this does not test cross-backend RNG sequence identity.

All four original setup/call/teardown phases pass on both backends. Each step used one RTX 4090 on qh04, and all comparison operands are cuda:0. All 24 captured operand pairs pass the independent native reference with rtol=1e-5 and atol=1e-8; maximum absolute difference is 7.152557373046875e-7. Initialization artifact hashes and parameter-name lists match; candidate fallback is 0 to 0. This establishes bounded L1/L2 forward acceptance. These originals do not train/resume or request performance; no L3/L4 pass is claimed.

The earlier independently initialized runs and their activated-output mismatch remain unchanged in the historical evidence. They are not relabeled as passes. Current default-pin acceptance, BF16 reload, meta offload and the complete group C goal remain open.

| node ID | PyTorch Step | Jittor Step |
|---|---|---|
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_forward` | 247146.0 | 247166.3 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_prompt_forward` | 247146.1 | 247166.4 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_restuner_forward` | 247146.2 | 247166.5 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_side_bert` | 247146.3 | 247166.6 |

Actual Jittor source `1da1b1c5e1b572493fd71e52b61f7ff863c2e98a`; declared recipe `2656f4954c50a72e751c86ab014083036d97bcd0`.

[Evidence / 证据](c-swift-forward4-l2-cuda-20261208.json) · [Fixture / 夹具](../../tools/unit_swift_forward4_cuda_l2/run_gpu_fixture.py) · [Comparator / 比较器](../../tools/unit_swift_forward4_cuda_l2/compare.py)

Native: set C_GPU_SHARED_INITIALIZATION_MODE=capture and C_GPU_SHARED_INITIALIZATION_DIR to a new output directory, then run the published fixture separately for each listed node with --backend torch --node NODE --output REPORT. After completion, make the initialization artifacts read-only. Candidate: use C_GPU_SHARED_INITIALIZATION_MODE=replay with the identical directory and --backend jittor. Supply C_GPU_PLACEMENT_TRACE separately per case. Run compare.py --native NATIVE_REPORT_DIRECTORY --candidate CANDIDATE_REPORT_DIRECTORY --output COMPARISON_JSON; report/trace filenames follow CASE-official.json and CASE-placement.jsonl. The fixed private backend environment and offline resolver are prerequisites, not provided by the device fixture.

Gradient alignment is not applicable here: these originals compare inference logits through adapter activation changes, define no loss/backward/gradient assertion, and use nondifferentiable token IDs/masks as inputs.
