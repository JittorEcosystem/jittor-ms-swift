# UI-TARS-2B-SFT repaired configuration

`tests/test_align/test_template/test_vision.py::test_ui_tars` · `bytedance-research/UI-TARS-2B-SFT` · [835fcbf1b](https://github.com/King-Wood-Shen/jittor/commit/835fcbf1b9a253a4ea2850cdb42cdc7e02d4174c)

Both runs used Transformers 5.13.0 and the original agent.png. Step 275461.0 attempted to move a real scalar to the meta device during rotary initialization. Step 275478.0 tried to copy an unallocated buffer. The repair propagates metadata for detached floating tensors through scalar division, reverse powers and cloning. Step 275547.0 passed the clone check before timing out during inference. Step 275619.0 completed with a dedicated FlashAttention build cache. The test compares replies without executing GUI actions.

Native Step 275432.0 and Jittor Step 275619.0 (cscg-qh04, 5500 MiB) each used one RTX 4090 and verified 14 model files. Both passed the original ff512877 assertion comparing default and Jinja replies within each backend. Memory is the sampled peak. Jittor recorded zero fallbacks. This separate functional check leaves pinned, numerical and performance counts unchanged. See the [device and file receipts](f-astra3-ui-tars-profile-20261218.json).

## CUDA v2 review

[Input and reply checks](ui-tars-input-rotary-20261230.json) cover the default and Jinja templates. Each backend used one RTX 4090 on qh04. All 532 Swift files matched ff512877 before and after each run. The test file also matched. Both backends used the same screenshot. All four replies ended at token 75 and proposed a click at (246, 113). Count the original reply equality assertion once. No GUI action was executed. The offline 1 ULP language frequency difference and earlier failures remain recorded. No model score, training or performance credit.
