# Switching numerical parity and BF16 original CUDA pass

[中文](c-switching-l2-bf16-cuda-20261208.md) · [English](c-switching-l2-bf16-cuda-20261208.en.md)

Switching L2 reuses actual CUDA logits from native 247100.6 and candidate 248811.3. The original explicitly initializes LoRA A/B and Adapter weights/biases to ones; both use StructBERT revision 561c9b4cb4926a6f65d9d50c27ae4d8da7e31912. Four independent original operand pairs pass rtol=1e-5, atol=1e-8, with maximum absolute error 1.043081283569336e-7. Both original comparisons and meta offload/switching remain unchanged. This covers the default thread configuration; the optional USE_UNIQUE_THREAD=0 branch is untested. Actual candidate source is 0de4584ce2be7d824ab7494333fec8ecfdf5f335.

BF16 L1 reuses native 247100.1 and validates candidate 248766.4 at source 88d99e194fc560346efc2c095205f08b925a94df. All official phases pass; the original line172 compares two CUDA bfloat16 logits with fallback0. The shared Embedding padding mask now preserves half precision and the padding zero-gradient contract. Sixteen targeted CPU/CUDA regressions pass at248766.3. Earlier numerical failures remain recorded. This does not establish independent cross-backend BF16 L2: native and candidate random adapter initializations are not aligned.

Each Step allocated one RTX4090. These original tests have no loss/backward/optimizer trajectory or explicit performance threshold; no training or L4 claim is made. Runtime PR3 remains Draft:248766.5 failed structure collection due an import path and248905 is the missing structure/CUDA core/smoke follow-up. Default-pin and whole-C completion remain open. Switching L1 is reused without double counting; this batch adds one L2 and one BF16 L1.

[Evidence / 证据](c-switching-l2-bf16-cuda-20261208.json) · [Comparison](../../tools/unit_swift_switching_cuda/compare_switching_l2.py) · [Original CUDA fixture](../../tools/unit_swift_switching_cuda/run_gpu_fixture.py).
