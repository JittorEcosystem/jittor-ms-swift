# Ascend assets for direct reuse

This bundle hands existing work to the new repository: **8 bounded groups, 19 official tasks, 52 server source locations and 51 deduplicated source snapshots**. One additional Ollama export-flow entry is supported only by an export log and file inventory metadata.

The [reuse decisions](../../../support/ascend-direct-reuse.json) bind each group to explicit official tasks, evidence hashes, original source revisions, configuration limits and remaining work. The [source manifest](manifest.json) associates source locations with groups and deduplicates file bytes by SHA256 while retaining every source location. The existing [475 snapshots](../reusable/README.en.md) are not copied again.

| Group | Existing material | Remaining boundary |
| --- | --- | --- |
| PT / GRPO / GKD / PPO | Tiny 12-step entry points and observers; frequent PPO saves | Fresh-process PPO restore remains unaccepted; PT/GRPO do not inherit save acceptance |
| DPO / CPO / KTO / ORPO / SimPO | Bounded training, parameter collection and native comparison | Full DPO resume, long runs and new configurations |
| RM / ORPO recovery | Fresh-process RM restore; specified two-NPU ORPO 8→12 protocol | Other models, revisions and world sizes |
| Packing / padding-free / activation checkpointing | 20-step launch, TND and recomputation observations | Activation recomputation is not training resume; no FA3 or long-context claim |
| GaLore / MuonClip / qkclip | 20-step launch, updates and operator observations | Separate Muon, Megatron Muon and resume |
| HCCL / FSDP2 sharded SFT | Two-NPU four-step launch and per-rank audit | No checkpoint saved in this run; no resume or multi-node claim |
| FP16 FULL SFT | 20 steps, 21 updated parameters, native checkpoint comparison | Requires base plus overlay; the base alone is not accepted |
| Sampling / KV cache / LoRA merge | Batch2/top-k3, cache observations, independent merged-logit comparison | New models, external engines, serving and quantization |

## Using the bundle

Direct reuse removes duplicate from-scratch work for the same configuration and retains the existing implementation, parameters and audit procedure. Each `.source` is an **exact reference snapshot read from the server on 2026-11-03**, not a portable launcher or proof that these exact script bytes ran in the historical job. Historical acceptance stays bound to the reports, source revisions and configurations listed in the decisions.

Select scripts through the decisions. When restoring a `.source` to its original filename, preserve its directory relationships and inspect source guards, model/data paths, host-env, Python launchers, CANN/ABI, caches and scheduler allocations. Environment launchers, weights, data, caches, raw logs and arrays remain external. No source snapshot was executed for this handover. Some historical launchers hard-code device IDs or HOME; some batch scripts end with zero even after a child failure. Inspect each audit output and exit code instead of treating the batch exit code as acceptance. Do not submit the entire snapshot directory.

Core implementation and the FP16 overlay belong in Jittor/compat at their fixed commits. This repository does not duplicate core code or introduce private Swift patches. Check whether the target source contains the fixes and whether the current environment requires additional validation. Avoid rerunning unchanged configurations with complete evidence; new configurations and missing evidence cannot inherit historical acceptance.

All 52 source locations were checked against their SHA256. They do not include the 646 unavailable original inventory entries. The user confirmed that no additional backups exist; these entries remain unavailable. Overall historical task counts are provisional, and this bundle does not change current device support.
