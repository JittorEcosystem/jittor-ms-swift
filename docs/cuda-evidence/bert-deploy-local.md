# BERT service deployment: bounded local CUDA result

This records one selected run of the [public BERT deployment example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert), using its original service and client entry points. The tested local BERT classifier and `swift/test_bert` adapter ran in BF16 with Swift 4.5.2 at ff512877 and a task-local Jittor/compat 2.0.2 runtime. The result does not certify the repository's default installed stack.

| Level | Verified scope |
|---|---|
| L1 | Passed: the service loaded 349 model parameters on NVIDIA CUDA, served the selected requests, and reported zero measured fallback before and after. |
| L2 | Passed for the same pinned base model, adapter, tokenizer, BF16 precision and two fixed texts: an earlier independent native PyTorch 2.11 CUDA run matched token IDs, attention masks and labels; maximum absolute logit difference was 0.01416786 under the original `atol=0.08`, `rtol=0.02`. This numerical result comes from the separate inference run; the service HTTP endpoint returned labels only. |
| L3 | Not applicable to this stateless classification service. |
| L4 | Passed for the selected public workflow: unchanged `server.sh` and `client.py` were exercised through a separate `InferClient` process on two fixed Chinese texts. Both expected labels were returned. |

The task-local strict pytest completed with one passed test, zero failures and zero skips; the process exited zero. Twenty raw artifact entries were verified against the run manifest. The task-local runner, machine-specific command and raw logs remain outside this repository.

Two earlier attempts failed: the first test expected two published model IDs when the service correctly exposed one; the second could not establish the zero-fallback baseline. Their failures remain part of the internal record. This selected result does not cover other models, inputs, precisions, engines, classification quality or full formal-task acceptance.
