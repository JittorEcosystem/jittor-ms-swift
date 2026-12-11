# A146 deferred GPU queue

This is an execution-queue snapshot, not a new acceptance result. The 146 responsibility identifiers remain owned by A; 141 collected nodes and five collection-pending identifiers are kept separate.

## Queue disposition

| Disposition | Identifiers |
|---|---:|
| Reuse accepted evidence | 36 |
| CPU-only paused | 8 |
| Excluded from new GPU jobs | 30 |
| Deferred, incomplete | 15 |
| Remaining prerequisite/execution queue | 57 |

The 30 exclusions include different upstream/host/control-flow conditions; they are not 30 newly declared official skips. No accepted-node, L1–L4, or collected-node total changes.

## Deferred entries and recovery conditions

| Node suffix | Recorded blocker / recovery condition |
|---|---|
| `test_yufeng_xguard` | Paired L4 measurements now pass on 255723.0 after an offline comparator repair; Job FAILED1:0 remains. Only the prior raw-logit L2 gap remains. |
| `test_full_sft_minimal` | One-step L3 needs 18 GiB durable capacity and remains user-deferred; 255396.0 is a completed diagnostic only. |
| `test_grpo_minimal` | Mixed-device concat first error has no evidence-supported repair yet. |
| `test_cls.py::test_llm` | New L2 collector awaits confirmation; current saved_tensors_hooks does not invoke callbacks. |
| `test_embedding.py::test_embedding` | Native Flash runtime ABI and the full 110-update/22-save resource budget remain unverified. |
| `test_train_eval_loop` | Real EvalScope evaluation failed; isolated SDK dependency plan awaits confirmation. |
| `test_matches_reference_default_beta` | 256106.0,one4090: current-source boundedL4 passes; old source retained, no new complete-gradient or full-node count. |
| `test_matches_reference_other_beta` | 256106.0,one4090: current-source boundedL4 passes; old source retained, no new complete-gradient or full-node count. |
| `tests/megatron/test_embedding.py` | TP2 and TE/MCore prerequisites remain unresolved; two-GPU work is postponed. |
| `test_unsloth` | TorchVision extension-loader first error and cross-backend lifecycle remain unresolved. |
| `tests/megatron/export/test_export.py` (5 entries) | Executed a no-GPU collection preflight; missing `megatron` module, zero nodes collected. Restore an actual compatible runtime before collection. |

Exact full node IDs, all 146 dispositions, the 57-entry remaining order, source-snapshot identity, and retained-receipt hashes are in the [machine-readable queue](a-deferred-gpu-queue-20261211.json).

Rank genuinely ready missing stages by card count, observed peak memory, dependency readiness and expected total preparation/execution time. Use the remaining order only as a tie-breaker. Verify exact assets/data, original pressure, durable/local scratch and actual Slurm Step/card count before executing. Move past blocked prerequisites, preserve original assertions and passed stages, and keep raw logs/assets outside this repository.

The last completed 255396.0 used one RTX 4090 for the 219-token Native K projection diagnostic. It does not grant official L1/L2/L3/L4 acceptance or close the original training-batch numerical gap.

Latest diagnostic is terminal:256155.0,one4090, complete gradients and masks byte-identical; legacy norm assertion and Job FAILED1:0 preserved. No official pass; defer the comparison-contract decision and continue other gaps.

Queued: approved Qwen3 layer diagnostic **Job256229, requesting one4090**. Snapshot2026-12-11T13:00Z has no actual Step/allocated GPU count. Exact14assets and CLI were prechecked offline; each backend must reproduce old logits before comparing embedding,36blocks and final norm at37-token prefill/82-token cache. Historical38s/16m47s supports a35minute minimum backfill window, maximum still1hour. Inputs unchanged, accepted L1 not replayed, no new pass.
