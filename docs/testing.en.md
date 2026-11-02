# Testing and acceptance

[中文](testing.md) · [README](../README.en.md)

Host checks cover static provenance, environment/evidence rejection, package boundaries and tooling without JIT. Official execution requires the installed pinned Swift source and full dependencies:

```bash
python tools/run_host_tests.py
python tools/upstream_inventory.py
python tools/check_support.py
python tools/support_matrix.py
python tools/run_upstream_tests.py --backend jittor --device cpu --suite sampler-contracts --output "$STATE/official-jittor.json"
# Run in the independent oracle environment:
python tools/run_upstream_tests.py --backend torch --device cpu --suite sampler-contracts --output "$STATE/official-torch.json"
```

Repeat `--node tests/<file>::<node>` for exact official selections. Tests remain unchanged. Missing dependencies, collection errors, skip/xfail-only execution, wrong backend, source mismatch or fallback never count as passes. The runner clears pytest injection/autoload, enforces offline flags and expects model assets to be cached. CPU/CUDA entry points are not hardware acceptance; ROCm/Ascend require dedicated execution.

Actual installed Swift file sets and recipe versions are verified before/after execution. A version string, source copy or PyTorch self-comparison cannot substitute for Jittor. Raw evidence uses new external files and cannot overwrite earlier records.

A parent-process probe cannot establish each test/worker's device. Support promotion additionally requires every node's successful setup/call/teardown, independent oracle, reviewed numerical assertions and per-node tensor-placement traces on both sides. The generic runner never fabricates those traces, so successful execution alone cannot promote hardware support. See [support records](../support/README.en.md).

The [historical main report](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/docs/results/2026-10-15-swift-trainer-installed-source.md) retains measurement baseline `606b602e…`: bounded three-step tiny Llama FULL SFT L3 on CPU/CUDA, model-family 1/222, Trainer 1/13, task 1/5. It is not a new run against this repository's core pin and does not establish full-library support. Historical Swift-native LoRA is also distinct from Trainer `tuner_type=lora`.

Local `tool-contracts` cases cover controlled fixtures and tooling negative tests only. They remain maintenance records, not official workflow acceptance.

**Representative-configuration acceptance**: Before execution, choose a representative script, model/checkpoint, dtype, device, tolerances and target acceptance level that the current hardware can run, then compare against an independent native PyTorch reference with the same configuration. Metric tasks may omit a model/checkpoint but must identify the metric, inputs and state. Passing every script or model in a directory is not required. Unselected configurations or those without suitable hardware remain unverified, are not failures and do not block acceptance of the selected representative configuration. A pass applies only to the recorded configuration, not other models. “Partial” describes limited task coverage, not failure of the representative configuration.

## Fixed training protocol migrated from the core repository

`tools/training/` and `tools/run_training_protocol.py` own the full numerical protocol without importing the core repository's tests. `benchmark.py` remains the timing entry point. This protocol compares identical weights, seeds 0/7/19, every requested gradient and three optimizer updates. Host contracts do not establish numerical or device acceptance.

```bash
# From a clean integration checkout, with Python 3.11 and a C++ toolchain:
python tools/provision_training.py --state-root "$STATE/training" --run
# With independent environments already provisioned:
python tools/run_training_protocol.py --oracle-python "$ORACLE_PY" \
  --candidate-python "$SHIM_PY" --upstream "$UPSTREAM" --wheel "$WHEEL" \
  --device cpu --output "$STATE/evidence"
```

`support/training-protocol.json` pins upstream and core/compat sources. Install both `jittor` and `jittor-compat` from that Git commit; an unproven editable install is rejected. The launcher rejects identical interpreters, existing output directories, missing dependencies and source mismatches, with separate worker caches. CUDA requires an explicitly provisioned toolchain and device; ROCm/Ascend are outside this protocol. The daily CPU workflow runs the complete protocol and retains failure logs externally. Numerical acceptance has not been rerun after migration: `unverified-after-migration` does not upgrade support status.

**Representative-configuration acceptance**: Before execution, choose a representative script, model/checkpoint, dtype, device, tolerances and target acceptance level that the current hardware can run, then compare against an independent native PyTorch reference with the same configuration. Metric tasks may omit a model/checkpoint but must identify the metric, inputs and state. Passing every script or model in a directory is not required. Unselected configurations or those without suitable hardware remain unverified, are not failures and do not block acceptance of the selected representative configuration. A pass applies only to the recorded configuration, not other models. “Partial” describes limited task coverage, not failure of the representative configuration.

Offline collection also reopens the candidate’s installed Jittor and jittor-compat
metadata and RECORD files, checks every recorded payload hash, and matches the
framework commit pinned by the measured integration commit. Retain the candidate
environment alongside the evidence; a missing environment, empty receipt or
changed installation is rejected rather than accepted from JSON claims alone.
