# Group A CUDA first-error localization (2026-12-12)

This batch adds diagnostics and repair regressions only. **42 complete nodes and 66 remaining** are unchanged; classification and Qwen3 L2 remain open. Original configurations, assertions and tolerances are unchanged; passed originals are reused.

| Step | Actual GPU | Result and boundary |
| --- | --- | --- |
| 258462.0 | qh04, 1×4090 | The old cuDNN support probe consumes an extra RNG offset of 2048; the repaired probe consumes zero. Two new and two adjacent FP16/BF16 CUDA regressions pass without skips. Real-training logits/loss/RNG agree, but 189/393 gradients differ; diagnostic failed. |
| 258537.0 | qh04, 1×4090 | Three original first-microstep controls complete without profiling or mask retention. Forward/loss/RNG agree; only 204/393 and 226/393 gradients are byte-identical across consecutive pairs. The observer cannot be blamed from this evidence. After durable archival, subsequent source gates reach the Step timeout. |
| 258466.0 | qh04, 1×4090 | Each backend reproduces its original 13-token prefill. Embedding and block 0 agree; block 1 is the first differing boundary. |
| 258519.0 | qh10, 1×4090 | Minimal block-1 replay reproduces each full-model reference, with transparent capture wrappers. First difference is 3/53248 BF16 values entering o_proj. |
| 258611.0 | qh04, 1×4090 | Norm, RoPE, cache and actual SDPA input values/kwargs agree. Q/V strides differ. SDPA output differs at 3/53248 values, maximum absolute difference 0.0001220703125. |
| 258806.0 | qh04, 1×4090 | Four Native Q/V layouts, three repeats each, all reproduce Native and none reproduce Candidate. A profiler preserving the original output records concrete Flash Attention ATen/CUDA calls. Layout alone does not explain the difference. |

The 258537 source gates are separate: Native Core has 130 passes, 1 failure, 10 skips and 2 xfails (`test_array_migrate` fails); Torch Core has 231 passes. Structure contains failures before timeout without a final summary and is incomplete. No full-library or default-install certification is granted.

The source repair changes only the cuDNN metadata support probe from random to zero inputs, preserving training RNG and attention math. [Personal-branch commit aac680c](https://github.com/King-Wood-Shen/jittor/commit/aac680cfa6941e2beea08ee1b2ae6b90cb9b2417) is published with exact remote readback; it is not merged into Core main. This does not establish classification gradient fidelity or L2.

See the [machine summary and external receipt hashes](a-operator-localization-20261212.json). Raw arrays, full logs and caches remain outside the repository. Historical failures/timeouts remain recorded; timing is for scheduling only.

Subsequent single-GPU diagnostics add no official acceptance:

| Step | Actual GPU | Result and scope |
| --- | --- | --- |
| 258831.0 | qh08, 1×4090 | Real training forward, recompute and 28 backward calls selected cuDNN masked GQA with zero fallback; forward/loss/RNG fidelity passed. The subsequent structure bootstrap exited 3; the failure remains recorded. |
| 258881.0 | qh04, 1×4090 | Five synthetic repeats with the real metadata and mask contract had identical outputs and gradients. This does not explain real-training gradient repeatability. The complete separate structure gate had 1575 passed, 5 failed and 4 skipped; no full-library pass is claimed. |
| 258981.0 | qh17, 1×4090 | The Native frozen-original-mask self-check reproduced all 995 records byte for byte. A conditional reference using 196 saved Candidate masks captured all 393 gradients: 196 exact, maximum absolute difference 0.125. The final comparator incorrectly required the BF16 classifier-head gradient to be F32; the failed Job is preserved and decoding was repaired offline without new GPU work. No L2 credit. |
| 259057.0 | qh06, 1×4090 | Six functional/module combinations used the real saved 2×2 logits/labels. Candidate BF16/F32 without AMP produced loss 1.3927849531173706; BF16 AMP produced 1.390625 and different gradients. Ambient AMP requantizes explicit FP32 loss arithmetic. Native AMP also differs from its own F32 control; a fix cannot be assumed to reproduce Native AMP byte for byte. |
| 258843.0 | qh04, 1×4090 | Candidate output was reproduced exactly; the successful route was cuDNN GQA, while Native used Flash. |
| 258890.0 | qh06, 1×4090 | Three forced-cuDNN Native controls matched all 53248 Candidate values exactly. This isolates the provider difference without replacing the original Native Flash reference. |
| 258918.0 | qh04, 1×4090 | The Jittor Flash 2.8.3 BF16/head128 runtime built and loaded. The observer failed on raw Var.stride; the previously saved warmup already differed in 49017/53248 values, maximum 0.5224609375. An observer-only repair cannot establish numerical acceptance. |

258961.0 failed before training because the observer compared GPU-prefixed NVML UUID text to unprefixed Torch UUID text; zero training steps ran. V2 canonicalizes UUIDs while retaining strict driver/NVML/runtime identity checks. The original 196 random masks had no exact cross-backend matches. The stochastic-input-conditioned reference still differs, so the old gradient mismatch cannot be attributed directly to the observer or cuDNN.

The candidate CE fix protects the existing public native FP32 arithmetic and remains under isolated-source validation, including three-row mean reduction and backward inside AMP. The Flash follow-up first reproduces the old bad output and then varies only backend input contiguity; production dispatch stays pending that causal evidence. Passed stages are reused and original assertions and tolerances remain intact.

259111.0 (qh04, 1×4090) establishes the Flash layout cause: default and observed paths each reproduce the old bad output exactly. Changing only backend inputs to `contiguous().clone()` preserves logical Q/K/V bytes and reduces Native differences from 49017/53248 to 1/53248, maximum 0.0001220703125, with zero fallback. The old observer failure and large numerical mismatch remain recorded. All 28 archived compiled files, totaling18,426,248bytes, pass SHA256 checks; copying assets does not certify portability. The remaining BF16 difference receives no L2 credit.

259153.0 (qh04, 1×4090) completes six real2×2functional/module cases and24native AMP checks with the candidate CE guard. Full loss and gradient arrays match no-AMP controls for2/3rows, FP32/BF16, none/sum/mean and backward inside/outside AMP; fallback is zero. The subsequent loss suite reports4passed/11skipped. The new regression had been skipped inside the external-Torch-dependent class and has now been moved to an independent class for actual execution. Combined weight-plus-ignore coverage does not establish full coverage of distinct retained class weights.

Combined candidate813783e is under validation in259191.0 on one4090 at qh04; it has no terminal acceptance yet. The0GPU/4CPU source-regression request was rejected by cluster resource policy without a Job; shared-source CPU verification remains incomplete. Next, finish the independent CE and noncontiguous GQA regressions, frozen Flash replay and relevant source gates, then publish their scoped actual results.
