# Official unit test rerun status (2026-12-12)

The main snapshot is from 12:33 China Standard Time; the Group A classification row includes follow-up evidence after 17:05. [Official unit test progress](validation.en.md#fully-accepted-unit-tests)

Of 634 collected cases, 202 are fully accepted, including 101 CUDA cases and 101 CPU or host cases. Published CUDA level counts are 127 for L1, 70 for L2, 4 for L3, and 20 for L4.

| Case awaiting acceptance | Verified progress | Rerun job at the snapshot |
|---|---|---|
| Text classification mask observer | Four isolated cases passed on single-GPU `257962.0`; real microstep `258328.0` captured all 196+196 masks but failed CUDA RNG / 196-gradient fidelity. L2 remains unpassed. [Evidence and repair scope](../support/evidence/a-cls-mask-first-error-20261212.en.md) | `258462`, pending, one GPU requested; no actual Step |
| Qwen2.5-Omni vision template | The previous run exited at its storage preflight. Unused build cache was removed and a filesystem check met the current startup budget. The job rechecks space at startup. [Published frontend evidence](validation-b-omni-frontend-components-20261212.en.md) | `257912`, pending, one GPU requested |
| L2 for minimal pretraining and LoRA SFT | The Linear weight-gradient fix is limited to explicit CUDA BF16 with FP32 reduction and awaits device validation. | `257905`, pending, one GPU requested |
| GOT-OCR 2.0 vision template | The native baseline `248066.0` passed. The Jittor run will check vision LayerNorm before executing the original test. | `257961`, pending, one GPU requested |

The four jobs had no GPU allocation in the initial snapshot; Group A terminal results and its current pending job are updated above. Other groups retain their own snapshot and are not presented as live status. This update adds no acceptance credit.


Group A adds source repair regressions and actual operator localization; classification/Qwen3 L2 remain open and complete42/remaining66 are unchanged. See [staged boundaries](../support/evidence/a-operator-localization-20261212.en.md).
