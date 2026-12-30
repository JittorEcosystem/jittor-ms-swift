# Qwen3-4B · CUDA L1 / L2

`tests/test_align/test_template/test_llm.py::test_qwen3` · `ff512877` · [257281.0 / 278082.0](a-astra2-qwen3-4b-profile-20261219.en.md) · [46bc11d](https://github.com/JittorEcosystem/jittor-ms-swift/tree/46bc11d206bc2ab3e1f99ffa0f0083279f67f186/tools/unit_cuda_mac2/qwen3) · [JSON](cuda-unit-313154.json)

313154.0 · cscg-qh17 · 1 × RTX 4090 · 00:06:31 · 0:0

This acceptance covers the repaired BF16 configuration only. Transformers 4.56.2 and model revision 2c54d5a were used. L3 and L4 do not apply. The native JUnit passed in 257281.0, whose enclosing step failed with exit 21 during the earlier candidate comparison. Both candidate runs in 278082.0 passed the original Swift/Jinja assertion without fallback. The candidate was Jittor 1a4528f8c with FlashAttention 060c9188, identified by installation and extension evidence. The old comparator inherited an unrelated contract revision.

The independent audit verified 18 archived files and 14 model files. All 399 parameter signatures, token sequences, matched prefixes and 23,398,144 finite scores from 154 steps matched exactly. The single FP32 buffer differed only at inv_freq[37] by 2.9103830456733704e-11. The new step tested the rotary module alone. FP32 SLEEF powers computed from the model configuration reproduced the native frequency digest. Before and after the fix, positions 0–102 gave identical BF16 values for all 13,184 sine and 13,184 cosine entries on CUDA with no fallback. This justifies reuse of those generations only. No new end-to-end run or default installation coverage is claimed.
