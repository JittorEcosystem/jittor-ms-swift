# CUDA-20 streaming logprobs and core failure status

Updated: 2026-11-06

## Slurm outcomes

| Job | State | Result |
|---|---|---|
| 159115 | CANCELLED, 00:05:10 | Independent GDB observation was stopped after reproducing the empty-output invariant; no signal was caught. |
| 159117 | CANCELLED, 00:02:44 | Preliminary corrected-runner attempt reached non-stream HTTP 200, then streaming generation hit the core `outputs().size()` assertion. The fused segment had one op and an empty output snapshot. |
| 159123 | CANCELLED; final receipt absent | Corrected runner SHA `8f092811…` reproduced `fused_op.cc:223` at `batch_stamp_wanted=320`; the producer thread raised `JittorError` after two generated tokens. Pytest did not return, so there is no final test receipt. |

The runtime receipt for 159117 covers only the completed non-stream request (CUDA device present, fallback delta 0); it is not a passing result for the streamed request. For 159123, streaming failed before a final receipt. Raw local artifacts and hashes are retained in the CUDA adaptation board under each job run directory.

## Diagnosis work prepared

A local-only diagnostic patch records (1) the first BFS enqueue path for each op, (2) a bounded in-memory ring of final output-edge erasures with thread/time/batch metadata, and (3) matching records only when the empty-output assertion fires. It does not alter graph scheduling or release behavior. The diagnostic batch script passes `bash -n`, is capped at one GPU and 15 minutes, and uses a distinct build cache.

## Current gate

The remote upload of those private core source files and the diagnostic batch script was rejected by automatic review as outside the then-recognized authorization scope. No new Slurm job was submitted. A follow-up rerun was not submitted because the cluster connection failed (DNS lookup and controlled SSH connection). Awaiting explicit approval for the exact isolated upload and bounded diagnostic run. No source fix has been validated or pushed to the personal CUDA branch.
