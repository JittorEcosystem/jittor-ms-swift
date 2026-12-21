# Embedding original Jittor L1/L3 acceptance

The unchanged `tests/train/test_embedding.py::test_embedding` passes on **269015.0,qh17,oneRTX4090,COMPLETED0:0**,onepassed/zeroskips,UUID GPU-03f24f7f-9514-c906-f455-97cd5021f68e. It pins Swift ff512877,Transformers4.56.2 and pristine public cuda[9896a644](https://github.com/King-Wood-Shen/jittor/commit/9896a64404ed52118a3f80b21935e9341c525e11). The existing public sum_out implementation replaces the old private runtime dependency;no new production patch. Failed preflights268858.0/268911.0 remain retained without pass credit.

All original1745training/17validation rows,batch4,accumulation4,BF16,FlashAttention2 and the full epoch remain:437microsteps,110updates,22evaluations and22checkpoints5through110.702model parameters have physicalCUDA residency. All392FP32 adapter tensors change at every checkpoint versus initialization and the preceding save. Saved adapters equal the live model;fully loaded optimizer records equal live state by valueSHA. Every one of392optimizer counters reaches each recorded global_step,including110. Scheduler andRNG are fully read back. Logged loss/grad_norm stay finite;the final one-sample microbatch and zero gradient norm remain explicit.

Actual dense and packedBF16Flash forward/backward preflight passes with finite,nonzeroQ/K/V gradients. Training records12236varlen forward and12236backward Python dispatches;these are observer-boundary counts,not all internalCUDA replays or performance counters. Actual loaded core,utils andFlash ELF hashes are retained;frameworkfallback0.

Independent audit verifies Slurm,realGPU,JUnit,allmanifestSHA,22full checkpoint readbacks,alloptimizer counters and22finite evaluation records. The archive contains37files/22,035,866bytes(including a manifest that lists36files),compressed to2,525,199bytes,SHA25663caf1a1db13003ae77f09d25409e66b5276de64418caa5bb209fa2edfcc1802. Original checkpoints total1,336,125,832bytes,fully saved/read on exclusive node scratch then cleaned under the agreed protocol;permanent raw retention is not claimed.

Step2169seconds,pytest1092.95seconds and reported training1059.3557seconds include cold initialization,observation and readback. Allocator peakallocated1,513,934,336bytes(1.410GiB),reserved1,670,381,568bytes(1.556GiB) are scheduling-only,notL4. The existing one-thread DataLoader compatibility warning is preserved;worker-process parity is not certified.

**Jittor originalL1/L3passes;Native267216.0 is reused.** NoL2/L4,resume/inference,whole-library or default-installation credit. Independent uncontrolled trajectories and differing initial microbatches are not numerical parity. A remains43complete/65remaining;the original goal stays unfinished.

[Machine-readable evidence and fileSHA](a-embedding-candidate-original-269015-20261216.json) · [Retained failures and recovery](a-embedding-candidate-original-recovery-20261216.en.md).

## Initial parameters and data order

Step 279388.0 ran both loaders on one RTX 4090 on cscg-qh04 in 491 seconds. The official test at ff512877 used Transformers 4.56.2 and candidate core 168bd96c0. Both runs stopped before the first forward pass. Shapes, dtypes and SHA-256 matched for all 196 LoRA A and 196 LoRA B tensors and for input IDs, attention masks and labels in each of 437 ordered microbatches. The candidate recorded zero backend fallbacks.

Both JSON records have SHA-256 `0403e988e2d674a6d70dcaafc064c7b5826493a2c1061d8257369b1d9fb89949`. This check does not establish gradient or update agreement and does not change the results for 267216.0 and 269015.0.

## Accumulated gradients before the first update

279431.0 saved all four native snapshots before the candidate timed out. Only the candidate ran at 279577.0 (1,748 seconds including FlashAttention compilation). Both steps used one RTX 4090 on cscg-qh04. Both sides verified the initial adapters and each input batch against 279388.0. All 392 gradient tensors were present and finite at each observation. The candidate recorded zero backend fallbacks. The table reports training-step losses, gradient error relative to the native norm, and the number of positions where exactly one side was zero.

| Microbatch | Native | Candidate | Relative error | Zero mismatches |
|---|---:|---:|---:|---:|
| 1 | 0.008503853 | 0.008529872 | 3.82909% | 0 |
| 2 | 0.002586159 | 0.002596080 | 3.78309% | 2103 |
| 3 | 0.002524940 | 0.002542019 | 3.58208% | 848 |
| 4 | 0.003925391 | 0.003883719 | 3.10970% | 690 |

Only LoRA B gradients differed. No update ran and training L2 remains open.

SHA-256 (JSON) `83f4780427c2a718b5f21952d25f879b026d793dfbf292d9459430c203c77a2a`

## First microbatch forward trace

Step 284337.0 took 1,356 seconds on one RTX 4090 on cscg-qh04. Across 34 observations against native Step 284132.0, token embeddings and labels matched. Block 0 was the first differing output, with 2,671 changed values and six zero mismatches. Using each run’s own input, rounding to BF16 after normalization and again after scaling reproduced the final RMSNorm exactly. FP64 unit vectors computed from the last valid tokens differed from the respective outputs by at most 9.01×10⁻⁹ for native and 6.12×10⁻⁴ for the candidate. Scaled losses were 0.0085038533 and 0.0085298717 respectively. The diagnostic stopped before backward. Training L2 remains open.

SHA-256 (report.json) `6386e47e598023091f4aacfb2dd6dd0d628e0145ff1f82024ac996d850c59428`

## Normalization under CUDA autocast

Steps 284132.0 and 284337.0 each supplied an 8 × 1024 array of BF16 last-token representations. Native step 284572.0 supplied the normalized outputs, upstream gradients and input gradients. Candidate 285043.0 ran [Jittor c0dbc1e6d](https://github.com/King-Wood-Shen/jittor/commit/c0dbc1e6d1be8efede744497a7d48a7a3333b577) on one RTX 4090 (cscg-qh04, physical GPU 1) for 496 seconds. Three regression tests passed with zero backend fallbacks.

All 16,384 BF16 input gradient values matched exactly. The two FP32 outputs differed at 2,652 and 1,822 positions respectively. Both had a maximum absolute difference of 1.4901161193847656e-8 and identical zero positions. This result covers normalization only. The block 0 discrepancy remains open.

Receipt SHA-256 was `e68f2608ef832a09c1613ec36c77d0f9346d4b8e0182ba1bebeaba10827fa365`.

## First microbatch and normalization reduction order

Step 286320.0 on one RTX 4090 matched native step 284132.0 at the embedding lookup, all 28 transformer blocks and final RMSNorm. The pooled output differed at 1,864 positions and the scaled loss differed by 2.89e-8. The exact loss check failed.

Step 286555.0 ran [Jittor 94d087302](https://github.com/King-Wood-Shen/jittor/commit/94d0873020920bcfd724f2934a9d81d705c94848) for 455 seconds on one RTX 4090 (cscg-qh10, GPU 1). It grouped adjacent products in fours before reducing 256 partial sums. The new CUDA regression passed. Across both archived inputs above, all 16,384 FP32 outputs and 16,384 BF16 input gradients matched native step 284572.0 exactly, with zero backend fallbacks. This verifies isolated normalization. The four-microbatch training comparison remains open.

- 286320.0 report.json SHA-256 `37b1ed814cbc51dc739c573b9a3530f66251dc398906d1b6a9f7b93fd641e0ef`
- 286555.0 report.json SHA-256 `0d8d60938f16e0ed41c1467c21bad2e9398439f02976ee501617d6c7c20ccd3a`
