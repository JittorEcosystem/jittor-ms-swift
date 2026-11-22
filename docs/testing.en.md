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

Acceptance requires every node's successful setup/call/teardown, independent oracle, reviewed numerical assertions and per-node tensor-placement traces on both sides. The generic runner supplies the parent-process probe; the acceptance protocol supplies per-node traces. See [support records](../support/README.en.md).

The [historical main report](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/docs/results/2026-10-15-swift-trainer-installed-source.md) retains measurement baseline `606b602e…`: bounded three-step tiny Llama FULL SFT L3 on CPU/CUDA, model-family 1/222, Trainer 1/13, task 1/5. Historical Swift-native LoRA is also distinct from Trainer `tuner_type=lora`.

Local `tool-contracts` cases cover controlled fixtures and tooling negative tests only.

**Representative-configuration acceptance**: Before execution, choose a representative script, model/checkpoint, dtype, device, tolerances and target acceptance level that the current hardware can run, then compare against an independent native PyTorch reference with the same configuration. Metric tasks may omit a model/checkpoint but must identify the metric, inputs and state. The selected configuration defines the acceptance scope. Other configurations remain unverified; partial verification records the covered configurations.

## Fixed training protocol migrated from the core repository

`tools/training/` and `tools/run_training_protocol.py` own the full numerical protocol without importing the core repository's tests. `benchmark.py` remains the timing entry point. This protocol compares identical weights, seeds 0/7/19, every requested gradient and three optimizer updates.

```bash
# From a clean integration checkout, with Python 3.11 and a C++ toolchain:
python tools/provision_training.py --state-root "$STATE/training" --run
# With independent environments already provisioned:
python tools/run_training_protocol.py --oracle-python "$ORACLE_PY" \
  --candidate-python "$SHIM_PY" --upstream "$UPSTREAM" --wheel "$WHEEL" \
  --device cpu --output "$STATE/evidence"
```

`support/training-protocol.json` pins upstream and core/compat sources. Install both `jittor` and `jittor-compat` from that Git commit; an unproven editable install is rejected. The launcher rejects identical interpreters, existing output directories, missing dependencies and source mismatches, with separate worker caches. CUDA requires an explicitly provisioned toolchain and device; ROCm/Ascend are outside this protocol. The daily CPU workflow runs the complete protocol and retains failure logs externally. Numerical acceptance is pending.

Offline collection also reopens the candidate’s installed Jittor and jittor-compat
metadata and RECORD files, checks every recorded payload hash, and matches the
framework commit pinned by the measured integration commit. Retain the candidate
environment alongside the evidence; a missing environment, empty receipt or
changed installation is rejected rather than accepted from JSON claims alone.

## Acceptance criteria

<a id="cuda-acceptance-v2"></a>

### CUDA adaptation acceptance v2

CUDA-ACCEPTANCE-V2-20261122 assesses existing adaptations on four separate dimensions: **functional workflow** (real device, public API, valid output, no undeclared fallback), **numerical task quality** (tolerances and quality metrics applicable to the original example), **training and resume** (multi-step updates, state and fresh-process recovery when applicable to the original example), and **performance** (warmup, synchronization, matched-scale baseline speed and peak memory when the original example or user requires it, or when claiming acceleration). Record each as pass, partial, failed, blocked, not run or justified not applicable. Unmeasured performance does not support a speedup claim.

For each item, first identify the official scripts, enabled branches, original model, data and backend, acceptance conditions, and reusable evidence from its fixed support-table link. Functional acceptance requires the real device and backend, completion of the public entrypoint without a functional error, valid artifacts, and the original task semantics and quality. Evaluation retains the original sample count, predictions and metric; the two official language-model evaluation backends each require 100 examples and a reported accuracy. Check representative labels for classification, expected order for reranking, and tool names, arguments, call sequence and subsequent output for Agent. Apply quality thresholds from the original script or user. Investigate real deviations with a minimal reproducer; do not add token-by-token or tensor-parity gates without an applicable requirement. If the original configuration cannot finish because of OOM, record a functional failure; a smaller configuration is diagnostic or a separately bounded result.

An ordinary functional regression may report elapsed time, actual device and peak GPU memory from reliable existing logs, with the measurement method stated. Mark unavailable measurements not measured; do not rerun solely to fill this record. Evaluate performance L4 separately only when the original example or user requires it, or when claiming faster execution or lower memory: fix model, precision, device, input length, batch size, concurrency and backend configuration, then compare latency, throughput and peak GPU memory against an independent baseline after warmup and synchronization using a declared threshold. Ordinary elapsed time does not establish L4 acceptance. Reuse existing passes with matching identities and measure only real gaps.

Bitwise equality or matching floating-point SHA is not a universal gate for outputs, gradients, attention intermediates or cross-framework optimizer trajectories. Freeze inputs, mappings, valid domains, error formulas, samples and thresholds first; then inspect elementwise errors, local outliers and task metrics. Token IDs, labels, masks, shapes, dtype, device, frozen parameters, protocol semantics, required ordering and lossless same-implementation save/reload remain strict. New NaN/Inf in a valid domain is disallowed. Detection boxes need not have zero coordinate error, generated text need not match word for word, and a short text or a few tokens cannot establish quantization quality.

Preserve the original assertions, outcomes, failures and logs of upstream tests. Record the v2 assessment separately; it does not turn a failed upstream test into a pass. Reassess existing outputs and checkpoints offline only when source, model, configuration and device identities match. Mark missing evidence partial and freeze the budget before any additional measurement. A substitute model or one tested configuration cannot cover other applicable examples in the fixed link.

**Testing L4 in the table below means synchronized performance acceptance.** “L4 workflow” in earlier adaptation receipts is a different namespace and grants no performance result.

The fixed upstream entrypoint, repository tests and configurations explicitly requested by the user define acceptance scope. The following table describes applicable checks, **not universal sample-size or cross-model gates and not measured passes**. Run extra samples, held-out sets or task-specific budgets only when the original repository or user requires them; first reuse existing same-source, same-configuration evidence. Preserve earlier failures; optional extension results do not block completion of the original example.

| Task | Quality gate for review |
|---|---|
| Visual grounding | The fixed upstream `demo_grounding.py` uses only the `animal.png` image as its official input. Check classes, object counts and one-to-one matches; require IoU ≥ 0.95 for each matched box and absolute coordinate error ≤ max(2 pixels, 0.2% of the corresponding side), and report missed, duplicate and invalid responses. The roughly 30-image extension is optional research, not an acceptance or completion gate for this official example; preserve existing extension logs and earlier failures. |
| BERT GPTQ export | Check the fixed official recipe's model, calibration input, exported artifact and original inference assertions. Compare accuracy against a budget when the original repository or user requires one. The earlier extra hundreds of samples and 1 percentage point budget are not universal completion gates. |
| Language-model quantization | Check the fixed official recipe's configuration, artifact, reload and original inference. Compare NLL/PPL within the specified scope and budget when required by the original repository or user. The earlier extra three-way corpus evaluation is not a universal completion gate. |
| Agent tool calls | Check original-example tool names, required arguments, order and parseable results; normalize random IDs only where the contract permits. Extra prompt sets, success-rate and logits/NLL budgets apply only when the original repository or user explicitly requires them. |

**Unverified** means evidence is pending at the required depth. Host tests validate fixtures, adapters and tooling only. A bounded accepted cell covers its recorded nodes and assertions.

| Level | Required evidence |
|---|---|
| L1: runs | Real official API completes without errors; import success alone is insufficient. No numerical-equivalence claim. |
| L2: numerical parity | Independent native PyTorch environment; same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare outputs/logits/loss and every relevant input and parameter gradient, including None/zero/NaN/Inf masks. Declare dtype-specific atol/rtol before execution; equality is not necessarily bitwise. |
| L3: training/state parity | Multiple steps: loss, parameters and optimizer-state trajectories; checkpoint save/restore where claimed. |
| L4: performance acceptance | Synchronize execution, use realistic declared sizes, compare speed and peak memory against an independent baseline with a declared acceptance threshold; timing alone does not qualify. |

Every applicable level requires actual per-node tensor placement on the declared physical device and zero fallback. Record placement for each worker and node. CPU, CUDA, ROCm and Ascend results are independent. Inference or non-differentiable features may mark backward not applicable only with a specific reason.

Status meanings: **supported** is bounded by linked evidence; **partial** has explicit limits; **unsupported** requires a known incompatibility; **blocked** describes a recorded prerequisite or unresolved failure, not a pass (retain unverified/limitations until resolved); **not applicable** requires a reason.

The training support matrix displays NVIDIA / CUDA, AMD / ROCm and Ascend. CPU testing and recorded CPU evidence remain available in validation. Examples do not require CPU-first acceptance: run the selected configuration directly on its target device against an independent native reference on matching hardware, with the required numerical and gradient comparisons and zero fallback.

Validation shows CPU rows only for recorded CPU selections, results or execution evidence; it does not add an empty CPU checklist to every task.
