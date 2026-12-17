# YuFeng Guard: paired single-GPU L4 measurements

**The Slurm Job and numeric Step remain FAILED / 1:0.** Both measurements completed, but the task-local comparator failed afterwards on a string/Path SHA helper error. The one-line offline repair passed on retained reports; no GPU workload was rerun.

## Observed measurements

`255723.0`, one RTX 4090, same verified CUDA UUID; Swift ff512877 and candidate Core20a. Independent Native and Jittor processes ran sequentially in this allocation, without a fixed physical slot. Original Native 239532.0 is preserved.

| Template | Native median(s) | Jittor median(s) | Latency ratio | Peak allocation ratio | Replies |
|---|---:|---:|---:|---:|---|
| `original_default` | 2.625512 | 2.097259 | 0.798800 | 0.992530 | 5/5 match |
| `jinja` | 2.629678 | 2.089484 | 0.794578 | 0.992530 | 5/5 match |

Native/Jittor peak allocations are 1251442176/1242093568 bytes. Each template keeps 2 warmups + 5 synchronized measured calls, BF16, max_tokens=128 and temperature=0. All measured replies match; Jittor fallback stays 0. The unchanged limits are 3x latency and 2x peak allocation. The 14:03 Job walltime includes compilation/preparation and is scheduling evidence only.

## Failure, repair and acceptance boundary

The original launcher proceeded to comparison only after Native succeeded and the candidate explicit rc==0 guard passed. Both atomic reports and completion summaries are retained. The failure is `sha(__file__)` passing a str to a helper that calls read_bytes. The corrected helper wraps Path(path); the original error was reproduced and both str/Path inputs were checked. Replies, medians and peak values were independently recomputed before accepting the bounded measurement.

This closes the bounded L4 measurement gap only. Existing raw-logit L2 failure remains 80299/151936 elements beyond atol=rtol=0.01. Original L1 is reused; no pytest pass is added, the complete-node list and selected aggregate counters do not change, and default installation/full-library support are not certified.

[Machine-readable measurements and original/corrected checksums](a-yufeng-paired-l4-20261211.json). Raw logs, reports, caches and assets stay outside the repository.
