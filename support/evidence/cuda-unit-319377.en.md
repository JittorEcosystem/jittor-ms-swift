# Kimi-VL-A3B-Instruct

## CUDA v2 · scoped acceptance

Native 315247.0 and candidate 319377.0 passed the single-GPU test. The test prints a description. Both pytest replies describe a blue-eyed kitten with light and dark fur, with different wording about coat color. With expanded KV on both sides, the independent native capture matched the candidate reply and all 64 IDs. Scope is limited to expanded KV.

Independent captures 319416.0 and 319392.0 each contained 10,485,760 valid scores, all finite. The candidate pytest used fail-on-fallback and reported zero parent fallbacks on exit. The separate candidate capture recorded zero fallbacks at every step. [Devices and digests](v2-infer-output-320777.json)

Acceptance covers the official response in the documented configuration. The test does not return scores or require training, restoration or performance targets. Additional score comparisons still fail at the original tolerances. No numerical L2, L3 or L4 credit is added. Earlier stage results follow.

`tests/test_align/test_vllm_vlm.py::test_kimi_vl`

315247.0 (cscg-qh10, 15008 MiB) · 319377.0 (cscg-qh06, 15524 MiB)

Both runs used BF16, a 0.6 memory fraction, a 4096-token limit and a 23 GiB expert offload setting. The candidate used vLLM 0.29 with VLLM_MLA_DISABLE=1 and TRITON_ATTN, expanded keys and values in LBHNC layout and padded the RGB image with black borders using PIL. Both runs took 808 input tokens and generated 64. This leaves compressed MLA writes unverified. The response strings differed.

Native and candidate steps each completed the upstream test, which prints the response without a text assertion on one RTX 4090. Memory figures above are sampled peaks. The candidate parent reported zero fallbacks at exit. Worker checks cover startup only. Token scores were not collected. This functional result grants neither L2 nor pinned acceptance.

The candidate step took 466 seconds, including 436.70 seconds in pytest. Model loading took 56.20 seconds, including 25.74 seconds for weights. Engine initialization took 158.90 seconds for profiling, KV allocation and warmup. The optional DeepGEMM probe warned that libtorch.so was unavailable. The selected MoE backend was TritonExperts.

[JSON](cuda-unit-319377.json) · [2c93650](https://github.com/JittorEcosystem/jittor-ms-swift/commit/2c93650850640274be6bd3fb9eadc6e35307d790)

## Independent score comparison

Native 319395.0 and candidate 319392.0 each used a separate RTX 4090 on qh04. Both invoked only the pinned inference helper, captured 64 steps, reproduced their own functional responses and exited with code zero. The candidate reported zero fallbacks at every sample. Native shutdown forcibly cleaned up EngineCore after capture.

At the first step, 140,611 of 163,840 scores were outside tolerance. The first 49 tokens matched. At step 50, native scored tokens 71251 and 16331 at 15.8125 and 15.75 respectively. The candidate scored both at 15.75 and selected 16331. Across the 50 steps with identical input prefixes, 3,504,467 of 8,192,000 scores exceeded absolute and relative tolerances of 0.01. The maximum absolute difference was 1.265625. L2 failed.

The first two candidate score files were written 54.415 seconds apart. Thirteen Jittor source-to-library intervals within that gap totaled 52.955 seconds. The largest was 6.434 seconds for a width-2048 normalization artifact. Shared cache timestamps show overlap only and cannot establish dispatch or kernel duration. [Per-step data](vlm-score-319395.json)

## Matched expanded KV configuration

[Native 319416.0](kimi-expanded-319416.json) took 224 seconds on one RTX 4090 on qh04 with a sampled peak of 16,004 MiB. This comparison reused candidate 319392.0 without rerunning pytest. Both used the V1 model runner, synchronous scheduling, expanded BF16 keys and values, LBHNC layout and Triton attention with fused grouped top-k disabled.

All 64 generated tokens and the complete responses matched. Of 10,485,760 vocabulary scores, 4,179,600 exceeded tolerance. The maximum absolute difference was 2.3671875. L2 failed.

The two native runs also first differed at token 50. Unlike 319395.0, native 319416.0 scored tokens 71251 and 16331 at 15.75 each and selected 16331, matching the candidate. Across the 50 steps with the same input prefix in all three runs, 3,579,975 scores differed beyond tolerance between the new native run and the candidate. Multiple runtime settings changed together, so this result cannot isolate a single operator.
