# CUDA-20 validation status: shared-pool run 161181.7

Date: 2026-11-07.

The official `tests/deploy/test_logprobs.py::test_pt` passed once: **1 passed, 0 failed**, pytest duration **389.47 seconds**. Both non-streaming and streaming HTTP requests returned 200. The run checked 2 non-streaming scored tokens, 11 streaming scored tokens, 55 top-logprob entries, final usage of 11 tokens, CUDA execution, and zero backend fallback delta.

## Acceptance

This successful run does not establish that the intermittent core streaming regression is fixed. Earlier runs of the same candidate failed; this run did not reproduce the empty-output fault, so it produced no failure-path trace. Candidate acceptance remains pending repeated stable runs on the exact candidate or a reproduced failure correlated with edge and exception evidence.

An earlier pool step was stopped after stalling without completed requests or a test receipt. It was not a pytest failure. The runner issue was corrected to preserve scheduler-provided CUDA visibility and record run identity.

The local task board is now in **review** state. The run's detailed scheduler receipt, runtime receipts, JUnit output, and raw logs are retained in the task evidence archive.