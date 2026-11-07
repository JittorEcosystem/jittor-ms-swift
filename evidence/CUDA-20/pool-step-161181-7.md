# CUDA-20 validation status: streaming regression remains

Date: 2026-11-07.

## Observed runs

The official `tests/deploy/test_logprobs.py::test_pt` passed once on the semantic diagnostic candidate: **1 passed**, pytest duration **389.47 seconds**. Both non-streaming and streaming requests returned 200. That run checked 2 non-streaming scored tokens, 11 streaming scored tokens, 55 top-logprob entries, final usage of 11 tokens, CUDA execution, and zero backend fallback delta.

Five later streaming attempts failed on the same semantic candidate, across diagnostic-only instrumentation revisions:

- One failed with `aiohttp TransferEncodingError` because the response stream ended before its declared content length. The non-streaming request completed; no stream completion was recorded.
- One reproduced `fused_op.cc`'s `outputs().size()` invariant failure at batch stamp 320 with one op and an empty output snapshot. The HTTP headers were 200 and the non-streaming request completed. The task stopped its own step after the client remained blocked; the cleanup exit code is not a pytest verdict, and no final pytest/JUnit receipt was produced.
- Another failed after the non-streaming request completed, when the server segfaulted before any streamed token. No plan or FusedOp failure trace appeared.
- A further attempt produced two streamed scored tokens and HTTP 200 headers before the server segfaulted; the client reported `TransferEncodingError`. Instrumentation recorded an empty execution plan at stamp 320 (`ops=0`, `vars=0`, no outputs or edge/enqueue audit records) before the stream crash. It did not emit an `update_ops` entry or the `outputs().size()` assertion, so the empty plan has not been causally linked to the earlier producer invariant.
- The latest attempt returned HTTP 200 and five streamed scored tokens (25 top-logprob entries), then failed with `TransferEncodingError` before final usage. Instrumentation recorded a valid stamp-320 plan (`ops=1`, `vars=1`, one output, one producer audit and one enqueue audit). The empty-run, `update_ops`, and empty-output assertion traces did not appear. This did not reproduce the empty plan or establish a causal link to the earlier invariant.

The regression is intermittent and remains **not fixed or accepted**. These runs show one pass and five streaming failures of the same semantic candidate. A separate source-hash preflight stopped before pytest and is not counted as a test result.

## Acceptance and next evidence

The core owner needs to trace the failing producer identity and caller/thread in a run that captures the relevant invariant. The empty stamp-320 plan from one run was not repeated in the latest run, which captured a valid one-op plan. The enqueue source and edge-removal thread/call stack remain unknown. The root cause must be established before accepting a semantic fix.

An earlier pool step was stopped after stalling without completed requests or a test receipt. It was not a pytest failure. The runner issue was corrected to preserve scheduler-provided CUDA visibility and record run identity.

The local task board remains in **review** state. Detailed scheduler receipts, runtime receipts, pytest/JUnit output where available, and raw logs are retained in the local task evidence archive.