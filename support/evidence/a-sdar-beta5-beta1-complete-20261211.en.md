# SDAR beta5/beta1: complete acceptance of two originals

Only these exact node IDs receive all applicable original-stage acceptance in the recorded configuration:

- `tests/train/test_sdar_loss.py::test_matches_reference_default_beta`
- `tests/train/test_sdar_loss.py::test_matches_reference_other_beta`

| Level | Retained actual evidence | Accepted scope |
|---|---|---|
| L1 | Paired253799.0 | Setup/call/teardown pass on both backends for each original, no skip/xfail, unchanged original source |
| L2 | Paired253799.0 | Original4x6 float32 inputs/mask agree losslessly; actual loss/four metrics maximum difference0, frozenatol=rtol=1e-5 |
| L3 | Original source | Pure-function reference assertions; no training,optimizer or checkpoint; inapplicable |
| L4 | Paired256106.0 | Frozen64x2048 float32 token-mean companions; beta5/beta1 latency2.692082/2.745467x and peak0.643540x, within declared3x/2x limits |

Both stages use Swiftff512877, advantage source2661cc49 and candidateCore20a684b. Each actual Step uses oneRTX4090 with independent Native/Jittor processes in sequence and fallback0. See the [original returns](a-sdar-beta-modes-return-metrics-20261210.en.md) and [same-source L4](a-sdar-current-paired-l4-20261211.en.md).

Actual student/teacher/mask and loss are requires_grad=False on both backends, and neither original calls backward. There is no requested original gradient graph; an additional gradient workload is not invented as an acceptance prerequisite. The gradient-enabled performance companions retain only their original L4 contract, without a claim for complete gradients on other inputs.

This combines passed evidence without a new GPU job or original replay. A complete CUDA nodes increase36to38 and incomplete applicable GPU scope decreases72to70. Collected141,collection-pending5 and existingL1-L4 level counts remain unchanged; stages are not counted twice.

Acceptance is limited to the frozen-input bridge and recorded public-Core20a override, **without default-installation or full-library certification**. Other SDAR nodes are not granted acceptance; neither256155.0diagnosis nor the old seq-sum norm failure is counted as a pass. Earlier optimized-source L4 remains separate.

[Machine-readable per-node acceptance and retained-file hashes](a-sdar-beta5-beta1-complete-20261211.json). Raw reports,logs,models and caches remain outside this repository.
