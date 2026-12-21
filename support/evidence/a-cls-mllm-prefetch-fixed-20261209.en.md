# Prefetch repair acceptance for the original InternVL2 classification test

The pinned original is [`tests/train/test_cls.py::test_mllm` in MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_cls.py#L44). This record grants only L1/L3 within the exact recorded runtime. The [machine-readable evidence](a-cls-mllm-prefetch-fixed-20261209.json) retains source, checkpoint and observer hashes.

The original retains InternVL2-1B revision `cea8f5f32fbe0e9ed13f5a568a920a6d83bc050f`, JD classification `#500`, batch 2, accumulation 4, one epoch and `save_steps=50`. Native original `247237.0` is reused. Jittor baseline `14ddb23eb445ad1a2b6192ecd3e5276df7beee78` receives only public single-worker prefetch fix `e3304d0b9e4c139c2cfb8af5b168307305d04757`, yielding controlled commit `72867c3a66e3665b6427b1ba0a5619770e150257`. Existing exact-asset resolution, eager overload declarations and canonical dense GQA conditions are retained, without new mathematical changes.

| Check | Verified result |
|---|---|
| Original execution | `251685.0`, qh06/s2, one RTX 4090, eight CPUs, 64 GiB; formal step and root job `COMPLETED 0:0`; original pytest `1 passed` |
| Complete training | 62 updates and 248 microsteps; all 337 optimizer states match every global step 1…62, with gradients enabled at every training entry |
| Saving | Checkpoints 50/62 each contain 337 finite adapter tensors; all 337 saved optimizer states respectively reach 50/62; all 337 adapter tensors change |
| Original inference | Five saved results from the final checkpoint; fallback zero before and after the entire original call |
| Memory | Peak 3878 MiB among 1152 whole-card samples; a sampled peak, not performance L4 |

An event-controlled single-GPU comparison identifies the defect: native `251665.0` retains gradient `[4.0]` while its process worker overlaps training. Old Jittor `251665.1` uses a thread whose `inference_mode` scope disables caller gradients, making the output non-differentiable. Fixed `251685.0` yields `[4.0]`, native no-grad zero, and still exercises the second sample. The patch only defers the next single-worker fetch.

Public CUDA regressions `251700.0/.1` cover `inference_mode` / `no_grad` and prefetch factors 1 / 2: all four old cases fail as expected, all four fixed cases pass, and 17 adjacent regressions pass without skips. The broader structure suite reports 1574 passed, six failed and four skipped: **the complete structure gate is not green**. Failures concern missing `asv`, existing docs/manifest/private paths and static registries. Relevant input files are unchanged from baseline; the complete baseline suite was not rerun and these unrelated files were not changed.

Root derived exit `1:0` comes from auxiliary `251685.2`, whose optional cache-copy file-count guard exits before creating its destination. It performs no CUDA workload and is separate from formal test `.0`. Historical `248883.0`, with all states stuck at 25, and the [test_llm update stall](a-cls-training-update-stall-20261209.md) remain retained. This repair closes only the original `test_mllm` training defect.

No independent numerical L2 or performance L4 is granted. Current repository default dependency pins, other models, image paths, TorchScript, multiple workers and full-library support remain unverified. Single-worker deferral does not make native gradient flags thread-local. See the [validation page](../../docs/validation-a-cls-mllm-prefetch-fixed-20261209.en.md).

Source delivery commit [`20a684b22332f1909e89b0ac3b0a485d46274238`](https://github.com/King-Wood-Shen/jittor/commit/20a684b22332f1909e89b0ac3b0a485d46274238) adds only the byte-identical regression, paired documentation/index and regenerated manifest relative to tested `72867c3a`, without runtime-code changes. Manifest generation and layout checks pass; the complete structure-suite result is not relabeled.

## Archived adapter comparison

Native 247237.0 and candidate 251685.0 both ended at step 62. Each pair had matching tensor keys and shapes and finite values. Candidate tensor hashes matched the training receipt. The error is the norm of the difference divided by the native norm. Matching step numbers do not establish shared initialization or input order. Training L2 remains open.

| Step | Different tensors | Relative error |
|---:|---:|---:|
| 50 | 337/337 | 1.413585 |
| 62 | 337/337 | 1.413587 |

SHA-256 (Native / Jittor)

- 50 · `1fbf480080bbd16fafbd98ae88c72bc9c65e275a189595901f6f9b0530f44372` / `9f199f56d00b37b2652706e695186d3ac91c57abc1afe0a1d3e69176e7b1c8e2`
- 62 · `6aa93ece52c385768a37f9315cdf0e8c95f1351a72705c1458505515068d15f9` / `aa91fc3dbf8fb1b76dcc17f1effd9fa2d2d4fe63e7dadfc0afefeb5afef81cd0`

## Shared first microbatch

Steps 280332.0 and 280428.0 each used one RTX 4090 on cscg-qh04 for 1,015 and 910 seconds respectively. Core d3d164c79 and the native reference used Transformers 4.56.2. Before copying the 337 native trainable tensors into the candidate, all 168 LoRA A tensors and the score head differed. All 168 LoRA B tensors matched. The input IDs, mask and labels matched by hash.

The native eager training step returned 0.98509216. The candidate configured for flash_attention_2 returned 0.96371162 with 5.67% relative gradient error. Reusing the native reference, the eager candidate returned 0.98318851 with 2.28% error. The latter error was 3.50% for LoRA B and 0.031% for the head. Both comparisons had 337 finite gradients, matching zero positions and zero candidate backend fallbacks. The configuration names do not establish that a specific kernel ran. No optimizer update occurred. Training L2 remains open.

- Native SHA-256 `e8e856de9d591814ff96f2d267044fd111d5770a906fc0916c1719f1585f4f40`
- Jittor (flash_attention_2) SHA-256 `926fad49f561097ade764f88f79c84bcef42bd36d2591b39a5d0a81515b9936d`
- Jittor (eager) SHA-256 `9590a6e16b456e657fbb9edbded43b42a505b486045210f4cfee4b7b8a0e6abe`

## First-microbatch cross entropy and score head, 2026-12-21

Step 283872.0 ran for 882 seconds on one RTX 4090 on cscg-qh04 with zero backend fallbacks. The probe used upstream ff512877 and candidate core 865afefb9. It reused 337 initial tensors and native gradients from 280332.0 and checked the input IDs, mask and labels. The candidate used the eager attention configuration and entered the low-precision log probability path.

Both losses were 0.9850921630859375 and all 1,792 score-head gradient values matched exactly. The strict comparison still failed. Of 4,400,896 gradient values, 2,262,653 differed across 168 LoRA B tensors. With atol and rtol each set to 0.01, 1,182 values exceeded tolerance. All zero positions matched. The probe stopped before any update. Training L2 remains open.

Candidate gradient SHA-256 `27fb0ce4acf9cac2c157a9ccbd83a12e155d844d9e7bf8b9ff043e81562cd51b`

## Frozen projection recomputation

Step 284100.0 detected a change at the layer 23 down-projection input during first-microbatch recomputation. To isolate the frozen Q, K and V projections with bias, the probe used a same-shaped normalization output from 284014.0 and differentiated the sum of each projection output. All three recomputed outputs differed from their first forward pass in 284274.0.

[Fix d52d5b4e8](https://github.com/King-Wood-Shen/jittor/commit/d52d5b4e8d46377059d0e1229e41a9e1ad7ba21f) preserves the cuBLASLt bias epilogue during recomputation. Step 284394.0 took 506 seconds on one RTX 4090 on cscg-qh04. Six CUDA regressions passed with zero backend fallbacks. For all three projections, the first forward output, recomputed output and input gradient matched native Step 284386.0 bit for bit. This probe did not verify the full first-microbatch gradients. Training L2 remains open.

SHA-256 (report.json) `c3f272ab83750bf5d2b98efe5d6913edaf091104774af72632bde22a2cb65cd1`

## First microbatch after the fix

Step 284802.0 used d52d5b4e8 and the archived native initialization on one RTX 4090 on cscg-qh04 for 930 seconds. All 18 observations matched 284014.0 bit for bit with zero backend fallbacks. The diagnostic required the gradients to reproduce the pre-fix candidate 283872.0. That assertion failed with exit code 1.

An independent comparison of 337 archived gradient tensors against native Step 280332.0 found the same loss of 0.9850921630859375. Of 4,400,896 gradient values, 958,099 differed, with a relative L2 error of 0.3821%. At absolute and relative tolerances of 0.01 each, the count outside tolerance fell from 1,182 to zero. All zero positions matched. The probe stopped before the optimizer update. Training L2 remains open.

SHA-256 (report.json) `ce73fba0552b892b5ac1fba856f60345495e2ebb648cd277a4cbd018260f5887`

SHA-256 (diagnostic849.json) `5336fa71a8d8e356069489e2c067ffb6f30570f2c354ee924865bd9e2648d480`

SHA-256 (candidate.log) `50f82952ff96bf379a8918d18eb51ccefe99de2c0926e94b010f50b5351c5f7f`
