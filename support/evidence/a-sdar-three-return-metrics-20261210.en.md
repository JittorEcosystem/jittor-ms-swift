# Group A: actual returned metrics from three SDAR originals

Pinned MS-Swift `ff512877` official nodes:

- `tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`
- `tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`
- `tests/train/test_sdar_loss.py::test_metrics_keys_present`

Independent Native and Jittor processes execute sequentially on the same single RTX 4090 in `253671.0`. Each unchanged pytest selection reports **3 passed**, with all nine setup/call/teardown reports passed, no skips or xfail, and root/numeric-Step exits `0:0`. Prior original stages are reused without duplicating selected-node coverage.

Original seeds, input shapes, float32, assertions and the retained frozen-input bridge are preserved. Actual arrays on both sides match the historical CUDA originals element by element. The read-only observer returns the production result unchanged. Production mathematics, upstream tests and acceptance tolerances remain unchanged.

| Acceptance | Result |
|---|---|
| Returned-value L2 | Three actual losses and twelve actual metrics compared individually under existing `atol=rtol=1e-5`; maximum absolute difference `0` |
| Original assertions | Original token-mean `atol=1e-6`, gate-mean `<1e-6` and metric-key assertions are preserved and pass |
| CUDA / fallback | Both processes use the same allocated cuda:0; Driver/NVML UUIDs agree; Jittor namespace ownership, CUDA enablement and zero before/after fallback are verified |
| Provenance | Native Torch 2.11.0+cu130; Jittor 2.0.2 at `20a684b22332f1909e89b0ac3b0a485d46274238`; original `advantage.py` hash pinned |
| L3 / L4 | L3 is source-inapplicable. No performance measurement or new L4 is granted; historical L4 remains limited to its recorded source scope |

This supplements actual returned-value evidence without duplicating existing L1/tensor-L2 level counts or merging cross-version performance evidence into new complete-node acceptance. Group A complete CUDA count stays 35. Current defaults and the whole A146 inventory remain uncertified. [Public fields and all fifteen comparisons](a-sdar-three-return-metrics-20261210.json); raw inputs, logs, JUnit, device and cache proofs remain outside the repository.
