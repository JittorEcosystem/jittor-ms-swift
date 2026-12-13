# Public Conv default policy: bounded original-pixel full vision24 stage

For pinned MS-Swift `ff512877`, `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf`, model `OpenGVLab/InternVL3_5-1B-HF`. Step **262862.0** COMPLETED/0:0 on one RTX 4090 at qh04: job108s/step107s. Timing is scheduling evidence only, not L4.

Private candidate tree `3810fd6c0eb2542101a4ad8a48d366103d9565dc` captures the public Torch default benchmark=False in its owner's real Conv constructor/JIT policy. No explicit benchmark setter was called. Torch=False and Native=-1 remain unchanged; both actual cudnn_conv_op logs record captured_policy=0/effective=0. This verifies this default-policy execution, not default installation or every Conv shape. Historical default failure262353.1 and explicit-setter pass262800.0 retain their original scopes.

The original five `[5,3,448,448]` BF16 tiles,436 actual CUDA BF16 parameters, full24-layer vision tower and original final LayerNorm are retained, including patch Conv. All436 actual parameter values match the checkpoint bits; aggregate FP32 SHA `3f132f38c08d8bc8cc9637b346ec53770b8b530e8aca534b015097715519b492`.

Each of two `[5,1025,1024]` BF16 outputs contains10,496,000bytes and matches reused Native259411.1 byte-for-byte, including signed zero. Differing bytes/elements and original.01/.01 violations are all0; the repeats also match. Raw SHA `b2bb0e11b1f625065cb20d446461e678dc6731ad8c6033300ce344714a034f45`; FP32 SHA `90893e57850d92670577e3350396dd7a8a1b5c54450b1d1893a3cafd8a7b716f`. There are48 FA2 hits, no misses/casts, zero fallback, and the matched SDPA route remains; other default attention routes are not certified.

The genuine new GPU core SHA is `25405832c8bc34de868e72d7b3036096d5ed52d27e7b5ffc35b9e7ee94a7a137`. New FA2 uses normal CPU compilation followed by this Step's22-layout/9-header, actual symbol-provider and current-core-only mapping gates. The unchanged public plain BF16 head64 varlen forward+qkv VJP helper passes its original.03/.03 assertions; its SRC-decorated official framework node was not executed and receives no pass. Complete Jittor-home, Torch-runtime and external FA2 archives were retained, without general relocatable-install certification.

**The scope is the complete vision component only.** No projector, language tower or complete generation is run. No whole-model L2, official-level or full-node count is added. This private tree is unpublished; source inventories, default core pins and install support remain unchanged. Linux structure and private installed-wheel selftests passed, while stock wheel baseline and inherited Mac import gates remain open.

Independent CPU audit SHA `59a7044a021ba094b3f55e0cf869d50fb0b1b981d7f769eb94d83604748b6b77`; double-read manifest SHA `fd0dfb20b687cf8fb784660c548fc158391558dfff0284c3d8786d2abac2d4be`. Raw arrays, logs, weights and caches stay outside the repository. See [structured evidence](b-conv-owner-default-vision-stage-20261214.json).
