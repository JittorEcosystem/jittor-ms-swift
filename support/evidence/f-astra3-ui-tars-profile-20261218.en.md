# UI-TARS-2B-SFT repaired configuration

`tests/test_align/test_template/test_vision.py::test_ui_tars` · `bytedance-research/UI-TARS-2B-SFT` · [835fcbf1b](https://github.com/King-Wood-Shen/jittor/commit/835fcbf1b9a253a4ea2850cdb42cdc7e02d4174c)

Both runs used Transformers 5.13.0 and the original agent.png. Step 275461.0 attempted to move a real scalar to the meta device during rotary initialization. Step 275478.0 tried to copy an unallocated buffer. The repair propagates metadata for detached floating tensors through scalar division, reverse powers and cloning. Step 275547.0 passed the clone check before timing out during inference. Step 275619.0 completed with a dedicated FlashAttention build cache. The test compares replies without executing GUI actions.

Native Step 275432.0 and Jittor Step 275619.0 (cscg-qh04, 5500 MiB) each used one RTX 4090 and verified 14 model files. Both passed the original ff512877 assertion comparing default and Jinja replies within each backend. Memory is the sampled peak. Jittor recorded zero fallbacks. This separate functional check leaves pinned, numerical and performance counts unchanged. See the [device and file receipts](f-astra3-ui-tars-profile-20261218.json).
