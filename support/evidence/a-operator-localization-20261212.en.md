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

Next, trace actual training attention forward/recompute/backward calls using the unprofiled controls' forward/loss/RNG as fidelity gates, then isolate backward repeatability. Qwen3 requires selected-path and intermediate-precision evidence; ideal FP64 output does not replace original acceptance criteria.

See the [machine summary and external receipt hashes](a-operator-localization-20261212.json). Raw arrays, full logs and caches remain outside the repository. Historical failures/timeouts remain recorded; timing is for scheduling only.
