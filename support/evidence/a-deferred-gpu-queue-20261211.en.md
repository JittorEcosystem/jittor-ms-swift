# A146 deferred GPU queue

This snapshots execution and per-node acceptance reuse. The 146 responsibility identifiers remain owned by A; 141 collected nodes and five collection-pending identifiers are kept separate.

## Queue disposition

| Disposition | Identifiers |
|---|---:|
| Reuse accepted evidence | 42 |
| CPU-only paused | 8 |
| Excluded from new GPU jobs | 30 |
| Deferred, incomplete | 13 |
| Remaining prerequisite/execution queue | 53 |

The 30 exclusions include different upstream/host/control-flow conditions; they are not 30 newly declared official skips. Combining the two SDAR originals increases completeCUDA36to38 and reduces incomplete72to70; no duplicateL1-L4 or collected-count increase.

## Deferred entries and recovery conditions

| Node suffix | Recorded blocker / recovery condition |
|---|---|
| `test_yufeng_xguard` | Paired L4 measurements now pass on 255723.0 after an offline comparator repair; Job FAILED1:0 remains. Only the prior raw-logit L2 gap remains. |
| `test_full_sft_minimal` | One-step L3 needs 18 GiB durable capacity and remains user-deferred; 255396.0 is a completed diagnostic only. |
| `test_grpo_minimal` | Mixed-device concat first error has no evidence-supported repair yet. |
| `test_cls.py::test_llm` | New L2 collector awaits confirmation; current saved_tensors_hooks does not invoke callbacks. |
| `test_embedding.py::test_embedding` | Native Flash runtime ABI and the full 110-update/22-save resource budget remain unverified. |
| `test_train_eval_loop` | Real EvalScope evaluation failed; isolated SDK dependency plan awaits confirmation. |
| `tests/megatron/test_embedding.py` | TP2 and TE/MCore prerequisites remain unresolved; two-GPU work is postponed. |
| `test_unsloth` | TorchVision extension-loader first error and cross-backend lifecycle remain unresolved. |
| `tests/megatron/export/test_export.py` (5 entries) | Executed a no-GPU collection preflight; missing `megatron` module, zero nodes collected. Restore an actual compatible runtime before collection. |

Exact full node IDs, all 146 dispositions, the 57-entry remaining order, source-snapshot identity, and retained-receipt hashes are in the [machine-readable queue](a-deferred-gpu-queue-20261211.json).

Rank genuinely ready missing stages by card count, observed peak memory, dependency readiness and expected total preparation/execution time. Use the remaining order only as a tie-breaker. Verify exact assets/data, original pressure, durable/local scratch and actual Slurm Step/card count before executing. Move past blocked prerequisites, preserve original assertions and passed stages, and keep raw logs/assets outside this repository.

Earlier completed255396.0 used one RTX 4090 for the 219-token Native K projection diagnostic. It does not grant official L1/L2/L3/L4 acceptance or close the original training-batch numerical gap.

Latest diagnostic is terminal:256155.0,one4090, complete gradients and masks byte-identical; legacy norm assertion and Job FAILED1:0 preserved. No official pass; defer the comparison-contract decision and continue other gaps.

Qwen3 layer diagnostic256229.0 COMPLETED0:0(one4090): old references reproduce,embeddings agree,first difference block0. No acceptance credit. Next37-token block0/11weight replay is confirmed; complete preparation before GPU request.

Closed two originals: currentL1/L2 plus same-sourceL4 for beta5/beta1 are combined under original assertions, with reuse and no new GPU job. See [complete evidence](a-sdar-beta5-beta1-complete-20261211.en.md).

ThreeSDARtoken-mean/gate/metric-key nodes complete boundedL4in256682.0,reusing253671.0L1/L2.AcompleteCUDA41,remaining67; prerequisite/execution queue54.See[complete acceptance](a-sdar-three-complete-20261212.en.md).

Independent full-gradient analytic review completes beta3aggregation,with retained performance and no newGPU.A42,remaining66,prerequisite/execution53;old256155failure retained.See[stage audit](a-sdar-modes-complete-20261212.en.md).
