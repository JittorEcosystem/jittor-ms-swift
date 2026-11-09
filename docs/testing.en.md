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

Repeat `--node tests/<file>::<node>` for exact official selections. `--all-official-tests` selects all 111 pinned test files; `--collect-only` records collection without execution. Tests remain unchanged. Missing dependencies, collection errors, skip/xfail-only execution, wrong backend, source mismatch or fallback never count as passes. The runner clears pytest injection/autoload, sets common offline environment flags and expects model assets to be cached. CPU/CUDA/Ascend entry points do not establish hardware acceptance; ROCm still needs a separate runner. The per-file ledger retains empty pytest modules and their unexecuted script entries.

Actual installed Swift file sets and recipe versions are verified before/after execution. A version string, source copy or PyTorch self-comparison cannot substitute for Jittor. Raw evidence uses new external files and cannot overwrite earlier records.

`runtime_context.runtime` records `recipe_versions_before/after` and `installation_identity_before/after` before framework bootstrap and on normal or exceptional exit. It covers the original nine recipe packages, Torch/NPU/core/compat, the integration package and selected dependencies including ModelScope, MathVerify, HFHub and tokenizers; absent optional packages remain `None`. Identities bind actual installation and metadata directories plus safe digests and file identities for METADATA, RECORD, direct_url and related files, never raw direct_url content. Same-version replacements, root changes, dependency appearance/disappearance and read failures also reject success; unrelated packages changing the shared site-packages directory timestamp do not constitute drift. Exit checks preserve collected reports, `pytest_exit_code` and the original exception, recording additional guard errors separately. Installation changes fail even when all pytest reports pass. The parent requires complete, consistent installation-guard evidence for every current worker reporting success; an entirely missing guard cannot pass. This guard supplements complete source/RECORD ownership, numerical and device evidence; it cannot complete missing exit evidence after a forced process kill.

Installation snapshots call the standard-library `MetadataPathFinder` directly and read actual directory-backed `PathDistribution` metadata, bypassing third-party metadata finders. A compat shim may expose a different public Torch version without replacing the physically installed Torch distribution. The guard preserves actual `sys.path` precedence and all matching physical candidates, including duplicates and shadowed installations; changes to any recorded candidate still fail. Before/after search paths remain visible, while adding an unrelated path with no matching metadata does not invent installation drift. Absent physical metadata stays absent even if a virtual finder supplies it. Directory-backed dist-info/egg-info metadata retains its existing full file/root/inode/hash checks; archive or virtual metadata cannot substitute for that identity. This changes observation only, not public framework metadata semantics.

Candidate runs retain complete raw filesystem discovery before bootstrap, at the bootstrap boundary and on exit. The comparable `installation_identity_*` fields continue to describe the original installed scope. A single Core-generated Torch runtime projection may be recorded separately only after pinned framework VCS/RECORD ownership is verified and before original pytest collection. The observer binds the active InstallContext, registry and native owner to the already loaded source-owned activation reader; its exact runtime/site directory must lie outside original installation roots. The deployed entry, METADATA and top_level bytes must equal those specific RECORD-owned Core resources, with all other metadata files absent. This is an observer-derived ledger, not a Core-generated manifest, and nothing is written to Core resources or distribution metadata.

The raw projection and its complete source/copy/root/inode bindings are checked again on exit and by successful-receipt validation. Bootstrap changes to real installations, changes to any original duplicate candidate, unrecognized same-name paths, extra RECORD files, replaced copies, source/resource changes, altered ledgers or missing raw/provenance evidence reject success. Native runs have no projection exception. Bootstrap failures without sufficient provenance never filter unknown metadata. This observation boundary does not alter public metadata semantics or establish device/numerical support.

Automatic installation controls follow the installed SDK's actual API. The [ModelScope1.40.3 model entry point](https://github.com/modelscope/modelscope/blob/v1.40.3/modelscope/models/base/base_model.py) uses explicit `trust_remote_code` for remote model code/plugins; this is not a universal `auto_install=False` switch for preprocessors. An external batch may supply a provenance-recorded constraints file through [`PIP_CONSTRAINT`](https://pip.pypa.io/en/stable/cli/pip_install/) to constrain child pip's target-environment versions. Constraints do not install packages, establish source provenance or prevent same-version reinstalls. [Pip build constraints](https://pip.pypa.io/en/stable/user_guide/#build-constraints) govern isolated build environments and are separate from target-environment constraints. Retain the actual constraint path and before/after digests, and fail explicitly on conflicts; the runner does not change official tests, model requirements or timeouts to evade them.

`tools/test_materializer.py` prepares the external test directory. Selecting `tests/megatron/test_ray_gkd.py` adds the three original ff512877 `examples/ray/gkd/*.yaml` inputs and LICENSE at their original relative paths, preserving snapshot/tests and its lock. A separate manifest and reviewed Git blobs reject missing, modified or re-signed content, path escapes and symlinks. Worker and parent retain before/after asset identities; measurement sources include the materializer, manifest, YAML and license. Asset or cleanup failures still produce failure receipts. The host regression executes the exact original YAML contract function with PyYAML6.0.2, without framework imports. This verifies input layout, not the 16 Ray/Megatron nodes, real engines or device support.

Acceptance requires every node's successful setup/call/teardown, independent oracle, reviewed numerical assertions and per-node tensor-placement traces on both sides. The generic runner now observes actual test tensors, sources, lifecycles and process scope, retaining external JSONL traces and summaries. It creates no node probe, adds no synchronization and does not observe opaque C++ temporaries. Unmaterialized tensors, host-only nodes and unobserved workers cannot acquire device-pass eligibility. See [support records](../support/README.en.md).

Ascend uses `--device ascend`, Torch tensor device `npu` and Jittor build/dispatch backend `acl`. Load the verified CANN environment and set `ASCEND_RT_VISIBLE_DEVICES` from an actual allocation: `srun` may supply `SLURM_STEP_GPUS` without `SLURM_JOB_GPUS`. Both runtimes record board serial/PCIe identity, native extensions or installed receipts, and device identity before and after execution. `--default-device` explicitly configures official default tensor factories on the target device; explicit CPU inputs remain CPU. The seed and scope are recorded without changing upstream tests or counting host-only work as NPU computation.

The companion recipe pins Transformers 4.57.6 and TRL 0.26.2. The fixed Swift NPU patch module directly imports `transformers.models.qwen3_vl_moe`; the previous 4.56.2 recipe caused native-reference collection failures. The upgraded import trial establishes that dependency boundary only. The probe records materialized physical placement before scalar `.item()` readback. The test observer never reads tensors back: it caches source-path resolution and rechecks source bytes and path bindings at node completion. Pytest's importlib mode keeps identically named official modules in different directories distinct.

Ascend official units install core/compat from the separate [local framework source lock](../support/ascend-unit-recipe.json), which fixes the public default NPU device query, ACL half-precision `log_softmax` output dtype, dense `torch.testing.assert_close` comparison contracts, and bounded POSIX CPU shared storage with fd IPC and public multiprocessing child initialization. First CPU sharing requires nonempty, contiguous, exclusive storage. Existing private ACL pinned buffers without a child mapping remain unsupported across fork. NPU sharing retains its native no-op contract. Public dependency URLs retain the available 507742d baseline. The lock's fix commit is distributed in an external task Git bundle and is not advertised as remotely published. Verify and import that bundle into an external Git checkout with the required parent commit, check the final commit and changed-file hashes, install both distributions through real VCS installation from that checkout, then install the integration wheel with `--no-deps`. The runner verifies VCS/RECORD ownership and each installed runtime fix hash, with the full source lock checked before/after execution. Build-manifest hashes remain bound to that lock and the Git bundle and are verified with the source distributions; they are not represented as installed modules. Unavailable local sources fail. This lock applies to official units only and preserves historical CPU/CUDA identities and the fixed training-protocol source.

The candidate uses the documented `JT_NO_SIGNAL_HANDLER=1` opt-out with `PYTHONFAULTHANDLER=1` for crash diagnostics, keeping the default forked symbolizer helper out of single-process traces. Multiprocess compilation is also disabled explicitly. Processes and threads created by the tests remain recorded as incompletely observed and cannot grant NPU support.

The observer treats exact builtin string, numeric, byte-sequence and `None` types as tensor-free leaves, avoiding per-object inspection of large source-text lists during import-structure scans. Scalar subclasses retain ordinary object inspection. Every container is checked in its current state, so later tensor insertions remain observable; the observer neither caches a tensor-free-container assumption nor limits event or observation counts. Frame eligibility caches a boolean keyed by filename, module name, test root and module-prefix rules, clearing the cache at every node start. A new key still resolves the source path first, then uses a matching framework module to short-circuit path ancestry checks. Sources already registered for a node avoid repeated existence checks on each event; node completion still verifies every file, digest and path binding.

The final execution JSON retains an independent worker receipt and the parent's actual exit status. A native-extension crash, timeout, missing receipt or premature worker success cannot become a pass.

Before removing the external test directory, the launcher closes the process tree it actually owns. Linux uses a separate session and a private worker-only subreaper, follows kernel child lists including new sessions and adopted orphans, and signals through the originally held pidfds. Parent identity and original pidfd liveness are checked before and after branch traversal; PID reuse discards and retries the inventory, persistent changes fail closed, and a reaped supervisor PID is never reacquired. Before launching the worker, the supervisor enables parent-death notification so it can also close owned descendants if the OS terminates the controller. Windows starts the worker suspended, assigns a private kill-on-close Job Object before resuming it, and waits for the owned process handles to signal termination. Timeout remains exit124 and interruption exit130; startup, supervision and cleanup failures remain nonzero. Background descendants surviving a normal worker exit are also closed and recorded as failure. `process_control` retains real launch PIDs, supervisor/worker exit states and cleanup results; the original worker JSON and SHA256 remain separate. Process cleanup does not complete missing tensor, thread or multiprocess placement observations and grants no device support.

Raw JSONL uses a bounded 64 KiB I/O buffer. All observations and their serialized order are retained; node start, each lifecycle report, observation errors and node finish explicitly flush. Finish and exception cleanup flush and close before any placement receipt is published. A write, short write, flush or close failure rejects the node; forced process death may leave an incomplete trace, which cannot qualify without the complete raw audit and worker/launcher receipts. This changes file I/O only and adds no tensor evaluation, synchronization, sampling or observation cap. Host file-write measurements do not establish whole-test speed or device support.

Reopen the original traces with:

```bash
python tools/check_unit_evidence.py --input "$STATE/official-jittor.json" --output "$STATE/official-jittor.audit.json"
```

This rechecks raw bytes, locked official test sources, lifecycles, physical placement and launcher/fallback closure without requiring the deleted temporary test directory. Audit exit 0 establishes evidence integrity only; it does not grant device support. Independent native reference, installed/hardware identities and actual numerical assertion review remain required. Collection results and host-only nodes cannot substitute for NPU computation.

The [historical main report](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/docs/results/2026-10-15-swift-trainer-installed-source.md) retains measurement baseline `606b602e…`: bounded three-step tiny Llama FULL SFT L3 on CPU/CUDA, model-family 1/222, Trainer 1/13, task 1/5. Historical Swift-native LoRA is also distinct from Trainer `tuner_type=lora`.

Local `tool-contracts` cases cover controlled fixtures and tooling negative tests only.

**Representative-configuration acceptance**: Before execution, choose a representative script, model/checkpoint, dtype, device, tolerances and target acceptance level that the current hardware can run, then compare against an independent native PyTorch reference with the same configuration. Metric tasks may omit a model/checkpoint but must identify the metric, inputs and state. The selected configuration defines the acceptance scope. Other configurations remain unverified; partial verification records the covered configurations.

## Explicit live input assets for official tests

The official runner defaults all four SDK flags (`HF_HUB_OFFLINE`, `HF_DATASETS_OFFLINE`, `TRANSFORMERS_OFFLINE`, `MODELSCOPE_OFFLINE`) to `1`. A fully cached dataset can still require live Hub metadata to reconstruct a hashed builder configuration. For a reviewed whole-file input workflow, use `--allow-network-assets --asset-manifest "$STATE/inputs.json"`; this explicitly sets all four flags to `0` in the worker. Original test bytes, SDK calls, assertions, installation guards and tensor observations remain intact. Parent and worker retain the selected policy, actual before/after flags, configured endpoints with credentials removed, and the external manifest's SHA256. A successful worker missing this evidence is rejected.

The external JSON manifest uses `schema_version: 1`, `cache_roots` (existing absolute external directories), `immutable_files` (objects with integer `root` index, relative `path`, `bytes` and `sha256`), and `input_receipts` (objects with external `path`, `sha256`, `dataset`, `rows` and `content_sha256`). An input receipt must be the retained successful guarded asset-preparation JSON. For the prepared `AI-ModelScope/alpaca-gpt4-data-zh#20` input, the original job7734 online receipt binds 20 preprocessed rows with content SHA256 `f2040a0a65c585104290d3f0e879a782aba4e9ac73500adeab16feae3a023278`; its separate offline phase failed and remains a failure. Declare the actual prepared Arrow/data payloads as immutable files; do not manufacture cache aliases or change the SDK configuration to make them load.

Both launcher and worker hash files under the declared cache roots before and after execution, record additions/removals/modifications, and reject changed manifest, preparation receipt or immutable payload identities. Failures and exceptions still retain after facts and the original pytest result/error. Keep `PIP_CONSTRAINT` and the companion installation guard in the external batch: this flag permits input access and never authorizes package changes. Live SDK metadata, redirects and any new downloads remain explicitly in scope; equal hashes at the two inventory boundaries do not prove remote input immutability throughout execution. The preparation sample digest is provenance, not proof that a later online test received identical data. This mode grants no numerical, training or device support by itself.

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

`support/training-protocol.json` pins upstream and core/compat sources; the companion recipe uses TRL 0.26.2 throughout. Install both `jittor` and `jittor-compat` from that Git commit; an unproven editable install is rejected. The launcher rejects identical interpreters, existing output directories, missing dependencies and source mismatches, with separate worker caches. CUDA and Ascend require explicitly provisioned toolchains and devices. The Ascend entry point is connected; numerical acceptance still requires new execution evidence. ROCm remains outside this protocol. The daily CPU workflow runs the complete protocol and retains failure logs externally. Numerical acceptance is pending.

Offline collection also reopens the candidate’s installed Jittor and jittor-compat
metadata and RECORD files, checks every recorded payload hash, and matches the
framework commit pinned by the measured integration commit. Retain the candidate
environment alongside the evidence; a missing environment, empty receipt or
changed installation is rejected rather than accepted from JSON claims alone.

## Acceptance criteria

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
