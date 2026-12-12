# Official unit test rerun status (2026-12-12)

Slurm snapshot at 12:33 China Standard Time. [Official unit test progress](validation.en.md#fully-accepted-unit-tests)

Of 634 collected cases, 202 are fully accepted, including 101 CUDA cases and 101 CPU or host cases. Published CUDA level counts are 127 for L1, 70 for L2, 4 for L3, and 20 for L4.

| Case awaiting acceptance | Verified progress | Rerun job at the snapshot |
|---|---|---|
| Text classification mask observer | `257893.0` used one RTX 4090. Outputs matched, but the observer changed the final CUDA RNG state and failed the fidelity check. [Failure evidence](../support/evidence/a-cls-mask-first-error-20261212.en.md) | `257962`, pending, one GPU requested |
| Qwen2.5-Omni vision template | The previous run exited at its storage preflight. Unused build cache was removed and a filesystem check met the current startup budget. The job rechecks space at startup. [Published frontend evidence](validation-b-omni-frontend-components-20261212.en.md) | `257912`, pending, one GPU requested |
| L2 for minimal pretraining and LoRA SFT | The Linear weight-gradient fix is limited to explicit CUDA BF16 with FP32 reduction and awaits device validation. | `257905`, pending, one GPU requested |
| GOT-OCR 2.0 vision template | The native baseline `248066.0` passed. The Jittor run will check vision LayerNorm before executing the original test. | `257961`, pending, one GPU requested |

The four pending jobs had no GPU allocation or compute step at the time of this snapshot. This status update adds no acceptance credit.
