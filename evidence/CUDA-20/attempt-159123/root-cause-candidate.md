# CUDA-20 empty-output invariant: root-cause candidate

Updated: 2026-11-06

## Reproduced failure

The corrected runner was invoked in Slurm job 159123. Its non-streaming request completed with HTTP 200, CUDA enabled and fallback delta 0. During the streamed request, the producer thread raised `JittorError` at `fused_op.cc:223` after two generated tokens. The invariant reported `batch_stamp_wanted=320`, one op in the fused segment, and `snapshot_outputs=0`. The stream never produced a final usage/logprob reconciliation receipt.

The same empty-output invariant was independently seen in 159115 and 159117. No GDB signal was captured in 159115. These runs establish a repeatable core failure; they do not yet identify the edge mutation that causes it.

## Evidence-supported path

The observed Python stack is PEFT `LoraLayer._mixed_batch_forward` performing `result[sub_batch_indices_list[i]] += lora_output`. The Jittor compatibility layer routes this storage-preserving in-place add through `_copy_detached_storage`, which calls global `sync_all()` before the native copy.

On the C++ side, `Executor::run_sync` builds an `ExecPlan` by walking raw graph edges without holding `graph_mutation_mutex()`. `Node::release_inputs()` and `Node::free()` remove graph edges under that mutex. A plan/edge-removal overlap can therefore leave the planned op without a producer output by the time `FusedOp::update_ops()` snapshots it. This is a plausible causal sequence, not yet proven for op address `0x7f6c8724fe80` from job 159123.

## Why the next diagnostic is necessary

The prior producer-edge audit did not match any producer edge for the failing op. The missing information is whether the op first entered the plan through a producer edge or through a fetched variable's reverse consumer edge, and whether the same op's final output edge was removed before or after that enqueue. The local diagnostic captures enqueue origin and a bounded in-memory record of final output-edge deletion, then emits matching records only on the failing invariant.

A previous experiment found that simply holding the graph mutation lock during the planning walk deadlocked. Therefore, adding that lock is not a safe fix. No semantic source repair has been validated.

## Gate

The diagnostic upload was blocked by automatic review, and the cluster reconnect attempt did not submit a job. The local patch remains unvalidated. Keep CUDA-20 marked failed/pending diagnosis; do not mark streaming accepted or push the diagnostic as a fix to the personal CUDA branch.
