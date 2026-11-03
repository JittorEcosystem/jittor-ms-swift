# Migrating existing work

[中文](legacy-migration.md) · [Development](development.en.md)

Historical assets are imported from pinned legacy commit `3e13e819eccb7ce42d8a7bb6de627c307254ec95` (previous import `4bb0f4e341f380e3896fdcb0eabb3f617569fc40`) onto destination base `08f2f16bd9859d438d79567e0bf51ecc20c76251`. The [import manifest](../support/legacy-import.json) records original SHA256 values. `repository_baseline` and `repository_recipe_versions` in the historical index describe the old repository, not current installation pins. External raw evidence is not reverified and no device experiments are run.

The current 119 official task templates, 111 test-source entries, and GRPO companions (TRL 0.26.2, msgspec 0.19.0, explicit builtin loader and numeric prefix reward) are retained. Historical records do not enter current `runtime_runs`; paired support and validation pages remain generator-owned. See the current [GRPO recipes](../examples/grpo/README.en.md).

## Imported material

- [Historical evidence index](../support/legacy-evidence.json): four bounded results, original-record SHA256 values, model identity, framework dependency commits, version gaps and an eleven-algorithm backlog.
- [CUDA SFT recipe](../examples/deepseek_v2_lite/legacy-sft-cuda.json): arguments from the successful job's actual command, with machine paths replaced by placeholders.
- [Original synthetic input](../examples/deepseek_v2_lite/sft-input.jsonl): original bytes and SHA256 retained.
- [Qwen and Llama historical catalog](../support/legacy-qwen-llama.json): nine representative records reviewed, five involving Qwen. The [tiny Qwen3 SFT workload](../examples/qwen3/legacy-sft.json) preserves the 32-update/checkpoint-16 recovery protocol; original runners and input still need porting.

The original matrix has 3,138 lines. Its external discovery index contains 682 related run directories, including retries, diagnostics and failures; these are not pass counts. Tiny Qwen2 Adapter public three-step training/inference, tiny Qwen3 functional convergence/recovery, and eager/beam2 generation retain separate scopes. The Qwen3-0.6B r22 manifest describes intended checks without a verified terminal, so it remains unaccepted.

Later audits narrowed the old ORPO world2 numerical success: per-rank physical residency and forward snapshots were missing, and logs showed Jittor1.3.11.0. Target2.0-refactor acceptance was withdrawn; do not restore obsolete pass badges. Historical L4 may also mean public workflow rather than current L4 performance and cannot be translated directly.

| Historical job | Existing evidence | Boundary |
|---|---|---|
| CUDA `136885` | Complete Base BF16 fixed-input forward, CUDA residency, zero fallback; recorded logits hash matches oracle | No backward or generation acceptance |
| CUDA `140827` | Official Swift CLI, complete frozen Base, default PEFT last-block four-projection LoRA, one update, zero fallback | No convergence, multi-rank or recovery acceptance |
| Ascend `6890` | Synchronous Swift Trainer LoRA step, gradient/update norms, unchanged named base projections, zero fallback | Projection checks are not a bytewise check of the entire Base |
| Ascend `6912` | Default-async execution of the same bounded scenario, with actual async batches and zero fallback | No general async-training or algorithm-wide support claim |

With default B=0 initialization in CUDA `140827`, four zero A gradients on the first step are expected. A changes may arise from AdamW weight decay and do not prove eight nonzero gradients. Job `140966` changed initialization and remains separate from default-configuration acceptance.

Raw logs, models, checkpoints and complete exports stay outside the repository. Configure `LEGACY_CUDA_STATE` and `LEGACY_ASCEND_STATE` locally, then resolve indexed relative paths and hashes. These variables do not install or select a runtime.

## Versions and remaining work

The CUDA SFT used Jittor `a2afaf13983dc9348cde9d51093cdbff1239a6ae` and Swift `e1417c0ac378df3dac37010f51ffaeedea9f2911`, different from current pins. The later Ascend candidate source-lock records TRL 0.29.1, Transformers 4.57.6 and Accelerate 1.15.0; it must not be assigned to earlier SFT runs.

Historical cases have `current_repository_acceptance=false` and `acceptance_level=null` and do not enter current `runtime_runs`. Historical task levels are not interchangeable with repository levels.

1. Verify original hashes and collect existing algorithm job terminals and first failures.
2. Review and port the CUDA observer; recover Ascend runners against original `scripts.sha256`. The CUDA recipe depends on an observer not yet imported and is not directly executable.
3. Externalize machine paths while preserving objectives and default initialization. Failures and candidates remain unaccepted.
4. Audit equivalent implementations at the current pin in Jittor/compat. Port only missing, validated changes; do not copy framework code here.
5. Check actual sources and dependencies in a separate candidate environment. Do not bypass source guards or substitute version numbers for source identity.
6. Revalidate affected behavior, then register current evidence. Multi-rank training and full recovery need separate acceptance.

The Ascend runner, per-worker evidence, full recovery and complete portable algorithm scripts remain pending. The two synthetic rows serve a one-update check, not a convergence dataset; extending the one-step recipe does not establish convergence.
