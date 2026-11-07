# CUDA-20 validation status: streaming regression remains

Date: 2026-11-07.

## Observed runs

The official `tests/deploy/test_logprobs.py::test_pt` passed once on the diagnostic candidate: **1 passed**, pytest duration **389.47 seconds**. Both non-streaming and streaming requests returned 200. That run checked 2 non-streaming scored tokens, 11 streaming scored tokens, 55 top-logprob entries, final usage of 11 tokens, CUDA execution, and zero backend fallback delta.

Two independent streaming supplements then failed on the same frozen candidate:

- One failed with `aiohttp TransferEncodingError` because the response stream ended before its declared content length. The non-streaming request completed; no stream completion was recorded.
- The other reproduced `fused_op.cc`'s `outputs().size()` invariant failure at batch stamp 320 with one op and an empty output snapshot. The HTTP headers were 200 and the non-streaming request completed. The task stopped its own step after the client remained blocked; the cleanup exit code is not a pytest verdict, and no final pytest/JUnit receipt was produced.

The observed record is therefore **one pass and two streaming failures** for the same candidate. A separate source-hash preflight stopped before pytest and is not counted as a test result.

## Acceptance and next evidence

The intermittent core streaming regression is **not fixed or accepted**. The empty-output failure still has no matching producer edge, enqueue, or output-erase audit entry, so the enqueue source and edge-removal thread/call stack remain unknown. The core owner needs to capture that causal evidence and address the root cause before another candidate can be accepted.

An earlier pool step was stopped after stalling without completed requests or a test receipt. It was not a pytest failure. The runner issue was corrected to preserve scheduler-provided CUDA visibility and record run identity.

The local task board remains in **review** state. Detailed scheduler receipts, runtime receipts, pytest/JUnit output where available, and raw logs are retained in the local task evidence archive.