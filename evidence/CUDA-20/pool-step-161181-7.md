# CUDA-20 validation status: streaming regression remains

Date: 2026-11-07.

## Observed runs

The official `tests/deploy/test_logprobs.py::test_pt` passed once on the semantic diagnostic candidate: **1 passed**, pytest duration **389.47 seconds**. Both non-streaming and streaming requests returned 200. That run checked 2 non-streaming scored tokens, 11 streaming scored tokens, 55 top-logprob entries, final usage of 11 tokens, CUDA execution, and zero backend fallback delta.

Five later streaming attempts failed on the same semantic candidate, across diagnostic-only instrumentation revisions:

- One failed with `aiohttp TransferEncodingError` because the response stream ended before its declared content length. The non-streaming request completed; no stream completion was recorded.
- One reproduced `fused_op.cc`'s `outputs().size()` invariant failure at batch stamp 320 with one op and an empty output snapshot. The HTTP headers were 200 and the non-streaming request completed. The task stopped its own step after the client remained blocked; the cleanup exit code is not a pytest verdict, and no final pytest/JUnit receipt was produced.
- Another failed after the non-streaming request completed, when the server segfaulted before any streamed token. No plan or FusedOp failure trace appeared.
- A further attempt produced two streamed scored tokens and HTTP 200 headers before the server segfaulted; the client reported `TransferEncodingError`. Instrumentation recorded an empty execution plan at stamp 320 (`ops=0`, `vars=0`, no outputs or edge/enqueue audit records) before the stream crash. It did not emit an `update_ops` entry or the `outputs().size()` assertion, so the empty plan has not been causally linked to the earlier producer invariant.
- The latest attempt returned HTTP 200 and five streamed scored tokens (25 top-logprob entries), then failed with `TransferEncodingError` before final usage. Instrumentation recorded a valid stamp-320 plan (`ops=1`, `vars=1`, one output, one producer audit and one enqueue audit). The server emitted SIGSEGV. Offline symbolization places the fault in `count_fuse` at its indirect virtual call through `ops[i]` to `requested_backend()`; its caller chain goes through `build_exec_plan`, `Executor::run_sync`, and `sync_all`. This SIGSEGV caused the incomplete HTTP transfer.

The leading hypothesis is a stale or corrupted `Op*` during plan construction. The planner walks raw graph pointers before `Executor::run_sync` acquires the later batch holds, while concurrent node freeing can mutate or reclaim graph objects. The stack and source lifetime window support this hypothesis, but the run did not capture an op identity or core dump proving reclamation of that specific object. The earlier `outputs().size()` invariant was not triggered in this run.

The regression is intermittent and remains **not fixed or accepted**. These runs show one pass and five streaming failures of the same semantic candidate. A separate source-hash preflight stopped before pytest and is not counted as a test result.

## Acceptance and next evidence

The proposed minimal fix is to protect graph traversal and acquire strong holds for the plan's reachable output vars before releasing graph-mutation protection, then hand those holds into batch execution without a lifetime gap. The graph lock must not remain held through `count_fuse` or compilation. This proposal awaits review before implementation.

After the fix, run one exact official HTTP regression using the existing single-GPU pool and an exclusive cold cache. Have the independent Streaming owner rerun the accepted candidate before closing the task.

An earlier pool step was stopped after stalling without completed requests or a test receipt. It was not a pytest failure. The runner issue was corrected to preserve scheduler-provided CUDA visibility and record run identity.

The local task board remains in **review** state. Detailed scheduler receipts, runtime receipts, pytest/JUnit output where available, and raw logs are retained in the local task evidence archive.