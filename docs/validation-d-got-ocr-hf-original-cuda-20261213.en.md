# GOT-OCR HF original official CUDA acceptance

`tests/test_align/test_template/test_vision.py::test_got_ocr_hf` from MS-Swift `ff512877` passed its original L1 assertion in the recorded D-private profile. The original `stepfun-ai/GOT-OCR-2.0-hf` model, BF16, PNG, 289 input tokens, `max_tokens=128`, temperature 0, repetition penalty 1, seed 42, and the first 200-character assertion are unchanged. The test and helper AST match upstream;only the current Swift import entry is adapted.

| Record | Native reference | Candidate |
| --- | --- | --- |
| Step | `248066.0`, existing pass reused | `260907.0`, `COMPLETED / 0:0` |
| Device | 1 RTX 4090 | qh04, 1 RTX 4090 |
| JUnit | 1 passed, 0 failed/error/skip | 1 passed, 0 failed/error/skip |
| Original assertion | Exact first 200 characters | Exact first 200 characters |

Candidate GPU UUID: `GPU-4b797e8c-3982-9b01-dc17-43d77960643c`. All 471 model parameters are CUDA BF16;fallback count is 0. Frozen-input diagnostics match Native input RMS, Q/K/V, and RoPE cos/sin bit for bit and restore the first token. These diagnostic observations do not certify full-model L2.

The new D-private profile fixes implicit meta factory/context semantics so HF restores non-persistent RoPE buffers after loading. Explicit real devices,existing tensors,and nested contexts are preserved. All 15 CPU context comparisons, four floating dtype leaf/gradient-attribute checks, thread isolation, and actual HF buffer restoration passed. Prior BF16 LayerNorm/linear, constructor-dtype, and CUDA13 linkage fixes are retained. The original D 20/20 GPU and 5 CPU/host records remain unchanged.

This is a recorded private profile. Original-image uint8 antialiased bicubic resize uses a fixed Native Torch 2.13 CPU bridge with `GPU_used=0`;candidate model mathematics runs on Jittor CUDA. `channels_last_filters=False` and strict CUDA math are recorded. This does not certify the default installation, full-model L2, gradient/training, or L4. Elapsed time is used only for scheduling.

[Structured evidence](../support/evidence/d-got-ocr-hf-original-cuda-20261213.json) · [Source/replay manifest](../support/replay/D-got-ocr-hf-original-20261213/manifest.json) · [Independent original-assertion audit](../support/replay/D-got-ocr-hf-original-20261213/evidence/candidate-260907/original-independent-acceptance-audit.json) · [Raw JUnit](../support/replay/D-got-ocr-hf-original-20261213/evidence/candidate-260907/original/jittor-junit.xml)

The full framework source archive, model weights, frozen diagnostic arrays, and compilation cache remain on the server with pinned SHAs. The public bundle includes 11 source overrides, actual entrypoints, raw receipts, and the auditor. Replay requires restoring the complete source/environment/assets described in the manifest; partial patches do not imply default-framework support. Frozen diagnostic tensors are never injected into the original OCR case.
