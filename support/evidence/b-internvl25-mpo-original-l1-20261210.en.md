# Group B InternVL2.5-1B-MPO: official original L1

For pinned [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2), candidate `254192.2` completed [`tests/test_align/test_template/test_vision.py::test_internvl2_5_mpo`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) on one RTX 4090: **1 passed, 0 failed/error/skip; both original English and image-Chinese fixed-gold assertions passed exactly**. This is a candidate original-workflow L1 record. **The Job and Step remain FAILED**: after pytest completed, the runner accessed missing `_DeviceProps.uuid` while collecting device-UUID metadata. The original failure is retained; job success is not claimed.

| Item | Evidence and boundary |
|---|---|
| Original workflow | Exact `OpenGVLab/InternVL2_5-1B-MPO`, BF16, Transformers 4.46.3, tokenizers 0.20.3; seed 42, max_tokens 128, temperature 0, repetition_penalty 1. Original English greeting, original cat-image Chinese request and both fixed assertions remain unchanged |
| Original source | Function/helper file SHA256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`, byte-checked before and after pytest. Entrypoint setup restores `__main__` bindings, uses the frozen legacy model-type registration alias, resolves exact private assets and performs read-only model checks; assertions are unchanged |
| Assets and loading | Original checkpoint SHA256 `6713424c3bfad7ad94798f8627ff4aa9bc4dbc22cc50d5b3c35c17b732ca5aec`; all 637 parameter tensors match original checkpoint keys, shapes and BF16 values. All 938,193,024 parameters were on cuda:0/BF16. [Public fields](b-internvl25-mpo-original-l1-20261210.json) list 15 runtime-file hashes; the full original 20-file asset bundle was verified outside the repository. Cat-image SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da` |
| Repair identity | Candidate Git tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa` is an unpublished repair snapshot with product-source changes, **not an installable commit**. Loaded core SHA256 `c617485b5dd077fc5172dcf8fc88263999b7b768abdbd14e2555a55aa5d73e2c`. Repairs include RMSNorm, Linear, public FlashAttention and native-Var CPU cat placement. This record neither releases repairs nor isolates causality; no runtime mathematical replacement or module/tensor hooks |
| Post-pytest verification | Before the metadata error, the original runner rechecked source bytes, unchanged core identity and fallback=0. Original `runtime-end.json` was never written or recreated; the runner's subsequent JUnit recheck did not execute. Separately derived stage verification checks original JUnit, all 32 raw-archive file hashes and the numeric sacct Step; it is explicitly derived and does not alter raw evidence |
| Native reference | `248957.0` passed the English fixed gold but failed the later image-Chinese fixed gold. **Native did not pass the full original**; no paired original-pytest pass is claimed, and Native was not rerun |
| L2 / L3 / L4 | L2 remains unaccepted: candidate fixed-gold success does not establish Native numerical or task-quality parity. The pinned inference source has no training/restoration requirement or explicit performance threshold, so L3/L4 are inapplicable. Timing/memory serve scheduling only |

Only one CUDA L1 node is added. Whole-node acceptance and `aggregate_full` totals remain unchanged; default installation is not certified. Raw logs, JUnit, failed-job status, model/media assets, Native failure and derived verification remain outside the repository. [Validation summary](../../docs/validation-b-internvl25-mpo-l1-20261210.en.md) · [中文](b-internvl25-mpo-original-l1-20261210.md).

## Native rerun on December 17, 2026

Step `274557.0` passed in 44 seconds on one RTX 4090 at cscg-qh06 with PyTorch 2.13.0+cu130, Transformers 4.46.3 and FlashAttention 2.8.3.post2. The legacy model type alias and entry imports were retained. The original test and helper ASTs matched. All 25 input checks passed and all 637 BF16 parameter tensors were on cuda:0. Both the English greeting and all three Chinese caption sentences matched the original assertions. Earlier native step `248957.0` lacked FlashAttention 2 and omitted the last sentence.

The candidate text assertions from `254192.2` were reused. Its UUID collection failure remains on record. Full per-step logits and buffer comparisons are outstanding. L1, L2 and whole-node counts remain unchanged. [Receipt](b-internvl25-mpo-native-274557.json)

## Numerical review on December 18, 2026

Native step `274612.0` and Jittor step `274618.0` each used one RTX 4090 on cscg-qh06. Both original text assertions and both steps passed with zero Jittor fallback. The first capture `274613.0` stopped before inference on a binary digest mismatch. The subsequent capture independently verified tree `3305bc2b`, its patch and rebuilt core `2535eca5`. The earlier L1 device receipt failure remains on record.

**L2 failed.** All 637 parameters matched the checkpoint on both sides and 25 buffers matched exactly. With absolute and relative tolerances both fixed at 0.01, all 67 steps had mismatches among the 151674 logits per step. Maximum absolute difference was 1.296875. Native captured 362 arrays and the candidate captured 361, missing the vision input pixel_values. These data do not isolate the first source of the vision difference. Existing L1 and whole-node counts remain unchanged. [Comparison](b-internvl25-mpo-comparison-274618.json)

## External FlashAttention build control

Step 275978.0 passed the original assertions on one RTX 4090 with zero fallbacks under JITTOR_FLASH_ATTN_EXTERNAL_WHEEL_MATH=1. Against Native 274612.0, all 637 parameters matched the checkpoint and all 362 records were present. The 25 buffers and first 29 text-only logits matched exactly. Pixel values matched with different dtype labels. The vision output, image embeddings and remaining 38 logits exceeded the existing tolerance (rtol and atol both 0.01). The L1 count is unchanged. L2 remains open.

[8f5eb88d2](https://github.com/King-Wood-Shen/jittor/commit/8f5eb88d2c51c84e08aeb154c9071403cadaa96b) · [JSON](b-internvl25-mpo-comparison-275978.json)
