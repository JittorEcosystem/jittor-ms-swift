# InternVL3.5-HF precision build, full encoder and projector stages

Consistency-only L1 for `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf` reuses 259309.5. This batch accepts only the stated components and original fixed-input stages. Whole-model L2, complete-node and default-install acceptance remain open; official-level counts do not increase.

Actual layer0 Q/K/V and LayerNorm outputs already match Native bitwise. A toolchain-matched rebuilt FA2 baseline exactly reproduces the previous binary. UNFUSE_FMA alone reduces SDPA differences from 247 to 12. Restoring only precise division then makes all nine SDPA, full-attention, Q/K/V and fixed-Native-operand projection arrays bitwise exact in 259819.1. An independent no-fast-math control in 259819.2 is also bitwise exact. Original BF16, shapes, strides, scale=.125, dropout=0 and noncausal configuration are preserved.

Minimal source snapshot 79b6f368 retains fast-math and adds UNFUSE_FMA followed by prec-div=true to the official build flags. Both binary directories and import identities now include compile flags to prevent stale ELF reuse. CUDA/C++ operator sources are unchanged. Only the BF16 head64 noncausal forward object was independently rebuilt in the validated GPU binary; other specifications, split, backward and default installation are not certified.

| Stage | Actual Step | Accepted scope |
|---|---|---|
| Existing and new build contracts | 259895.1 | Eleven pass, no failures/errors/skips/fallbacks; structure contracts run with a real Torch-mode runtime. |
| Full 24-layer encoder on actual Native embedding | 259895.2 | Bitwise equal to Native259411.1 final output, max error zero; all436 actual GPU parameters match the original checkpoint; stable repeats, 96 FA2 hits and one C617 core. |
| Original pixels through full vision tower | 259895.2 | Still fails: 2,498,427 elements outside original .01/.01, max error43.5. Fixed-embedding acceptance cannot promote this branch. |
| Independent Native projector control | 259949.1 | Original actual input and six weights; full output exactly reproduces the prior unobserved whole-model output; repeat/manual controls are bitwise exact. |
| Candidate projector on actual original input | 259949.2 | Meets original .01/.01, max error .015625; repeat/manual controls are bitwise exact. LayerNorm4096 differs at87 elements. Pinned-Native-input first Linear and GELU are bitwise exact; final Linear still differs at369,987 elements, all within original tolerance. |

Remaining vision error is before the encoder in patch Conv/embedding. Four existing cuDNN layouts in259912.1 do not eliminate bit differences; the normal module exactly reproduces the old candidate. Actual Native cuDNN is9.20 and candidate maps9.27, but this difference is not yet a proven cause. Native CUDA13 and candidate CUDA12 libraries are not mixed. Exact-integer CPU sums diagnose rounding boundaries only and cannot replace Native finite-precision acceptance.

The entire259949 job is FAILED1:0. Completed projector stages retain their scoped results. The subsequent private Conv heuristic control259949.3 fails before numerical execution because jt.flags.cudnn_benchmark does not exist; it receives no acceptance. The control is corrected to the existing cuDNN module API and retried alone. Earlier failures/incomplete records remain preserved.

All247 files/294,915,237bytes across four archives were individually SHA256-verified. Raw tensors/logs remain outside this repository; only compact acceptance records are published. The private integration snapshot has no installable core release commit. Results on Transformers5.13.0/C617 do not certify default dependencies. Timing is scheduling-only; no L4 acceptance is claimed. See [structured evidence](b-hf-fa2-encoder-projector-stages-20261213.json).


Corrected candidate-only followup259971.1 completes on one RTX4090. Disabling cuDNN algorithm timing does not eliminate bit differences in any of the four layouts; the original missing stage remains unresolved. All60files/67,223,858bytes of this additional archive are individually SHA256-verified. Passed projector stages are not rerun and official counts do not increase.
