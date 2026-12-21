# Skywork-o1-Open-Llama-3.1-8B · CUDA L1 / L2

`tests/test_align/test_template/test_llm.py::test_skywork_o1` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff512877/tests/test_align/test_template/test_llm.py) · [JSON](a-astra2-skywork-o1-20261221.json)

Native PyTorch 2.13.0+cu130 `284545.0` and Jittor 2.0.2 `284545.1` each passed the original case on the same RTX 4090 on qh04, with one passing JUnit case per step. Both used Transformers 4.51.3 and the same 13 files transferred and verified during the native step at model revision `66e84281bc81615126d6ec7c1324c2adfcac5d2d`.

The Swift template produced matching 160-token prompts, 128 generated tokens and reply hashes. Last-position BF16 scores captured before generation processing were converted to FP32. All 128 × 128,256 finite values matched exactly across 16,416,768 comparisons with absolute and relative tolerances of 0.01. The candidate used isolated cuBLAS 12.4, cuDNN 9.19 and prebuilt FlashAttention with 4,096 hits, zero misses and zero backend fallbacks.

The parent job of the earlier step `280098.0` failed after extension digests changed. Both extensions and 19 metadata files retained their digests throughout this run. This record covers execution and numerical parity for this configuration only. Mathematical answer quality, long contexts and performance remain unevaluated. The full pinned acceptance count is unchanged.

[Same-GPU L4 measurements](a-astra2-skywork-o1-l4-20261221.en.md)
