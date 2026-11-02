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
