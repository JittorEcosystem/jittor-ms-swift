# Support records

`scope.json` owns the discovered scope; `upstream-catalog.json` enumerates the upstream model, method, Trainer and task axes. `upstream-suites.json` selects official tests. `results.json` records host checks and runtime evidence. Use `case.template.json` for a new case.

The CUDA functional validation for new special tokens is recorded separately in the [run evidence](evidence/CUDA-23-new-special-tokens.en.md). It covers one public `swift sft` configuration and fresh-process checkpoint reload; it does not constitute acceptance of the general official-test matrix.
The cached-dataset public export and CUDA SFT configuration are documented in the [runtime record](../docs/cached-dataset-runtime.en.md). It retains the original `0a23` install identity and does not replace or lower acceptance gates for the current `77236a` pin.

The single-GPU local Transformers adaptation for model-generated sampling is recorded in the [task acceptance index](evidence/SAMPLER-SAMPLE-cuda-bounded-20261107.json). It records a bounded four-row JSONL run; the official vLLM/four-GPU/vision/PRM and remote-data configurations remain unverified, and the CUDA support matrix remains unverified.

Hardware promotion requires complete upstream source hashes on both sides, companion versions, core/compat pins, real hardware, zero fallback, full per-node test lifecycles, an independent native Torch reference and numerical assertions. Each required node needs a placement trace with the real device, a positive tensor count, single-process worker scope and a 64-character trace SHA256. The generic runner now uses `unit_evidence.py` to retain actual test tensors, raw JSONL and source hashes. Parent probes, host-only nodes, unmaterialized tensors, observation errors and unobserved workers cannot grant device support. Ascend gates cross-check lifecycles, worker scope, NPU counts and physical residency; the device-side audit verifies raw trace hashes, while CI validates embedded receipts without server-private paths. Distributed cases still require worker-scoped evidence.

Runtime runs are indexed by run ID. Scope entries name required test nodes and refer to their device evidence. Candidate runs bind an independent oracle. Comparisons identify official assertions, reviewed nodes, scope and finite nonnegative tolerances. Qualified claims require limitations. Missing evidence remains unverified.

Run `python tools/check_support.py` and `python tools/support_matrix.py`. Use `--update` to generate the paired support and validation pages; do not edit generated statuses by hand.

## Validation template

`tasks.json` owns bilingual task names. Keep the vLLM-style matrix concise: one unit-test row first, followed by official example tasks and device links to stable validation anchors. CLI implementation entries belong in tutorial navigation. Validation pages retain the selected configuration, result, execution evidence and uncovered scope. Host summaries follow task records. Plans, failures and partial negative evidence must remain visible without rejecting an entire task.

## Retained tested configurations

`accepted-configurations.json` preserves completed representative configurations and original evidence hashes. `results.json` binds its digest. The generator displays either a historical-configuration pass or a tested-configuration pass in the existing task row, with the configuration, evidence index and limitations in that task's validation section. Raw logs, arrays, checkpoints and weights remain in the external evidence archive.

These conclusions apply to the recorded model, precision and source revision. They do not mutate runtime claims in `scope.json` or replace the current pin's source, device, independent-reference and numerical gates. The unit-test summary is validated separately. Update the registration file and generated pages together; do not extrapolate a retained result to another version.

## Required test-case acceptance

Retained functional and historical configurations do not replace corresponding test cases executed successfully in the new repository. Audit test files, node IDs, commands, source and installed identities, device, exit status and raw logs per task. Until verified, label records as pending test evidence audit and do not count them as final completion.

## Main-branch status display (2026-11-08)

The repository homepage and generated support matrix now consume `ascend-direct-reuse.json`. Explicit Ascend tasks show direct reuse with new-repository tests pending; Ollama is limited to export-flow reuse with loading pending. Each status links to original configurations, revisions, evidence and remaining boundaries. Reuse dispositions remain separate from current test acceptance and do not change device claims in `scope.json`.
