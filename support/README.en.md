# Support record maintenance

`tasks.json` defines official task names and order. `public-task-summary.json` is the sole public presentation source for the bilingual tables. It contains only device status, verified deduplicated configuration counts, model families, precision, and links to fixed prior public records. Internal execution evidence stays outside this repository. Official source links use the pinned Swift revision in `upstream/lock.json`.

The [historical index](representative-history.json) lists representative test nodes by device and the scope of paired examples. The presentation registry pins its digest and totals in `representative_history`. Deduplicate tests by node ID and examples by script and device. Check the frozen ledger, upstream file list and `tools/task_sources.py` before regenerating both languages. Historical records leave current release status unchanged. Keep raw receipts outside the repository.

Update the registry first, then run `python tools/check_support.py`, `python tools/support_matrix.py --update`, and `python tools/support_matrix.py`. Scan every file to be uploaded and run the host tests. Do not edit generated pages by hand. Device cells contain only bounded status and coverage; unit coverage counts selected official nodes, while example coverage counts distinct verified configurations. Omit an unverified count.

The first validation section counts only upstream Swift official `tests` cases. Parameterized cases count by collected node, and L1–L4 overlap. CPU/host behavior is separate. Example adaptations, tool contracts, and device probes do not contribute to the unit totals. An upstream source link is an index, not execution evidence. Historic results do not certify current pinned defaults; failures and exclusions remain in task validation sections and fixed prior public records.

Hardware promotion requires complete upstream source hashes on both sides, companion versions, core/compat pins, real hardware, zero fallback, full per-node test lifecycles, an independent native Torch reference and numerical assertions. Each required node needs a placement trace with the real device, a positive tensor count, single-process worker scope and a 64-character trace SHA256. The generic runner now uses `unit_evidence.py` to retain actual test tensors, raw JSONL and source hashes. Parent probes, host-only nodes, unmaterialized tensors, observation errors and unobserved workers cannot grant device support. Ascend gates cross-check lifecycles, worker scope, NPU counts and physical residency; the device-side audit verifies raw trace hashes, while CI validates embedded receipts without server-private paths. Distributed cases still require worker-scoped evidence.

<a id="validation-template"></a>

## Current pinned B-group Qwen2.5 tool-template original

- [Single-GPU native and Jittor official original with applicable-level boundary](evidence/b-qwen25-tool-original-cuda-20261208.md). L1 passes for this exact node only; the original has no paired numerical tensor check, and L3/L4 are inapplicable.
- [Validation page](../docs/validation-b-qwen25-tool-original-cuda-20261208.en.md).

## Current pinned B-group InternVL2 vision original

- [Single-RTX 4090 native and Jittor original evidence](evidence/b-internvl2-original-cuda-20261208.en.md). Exact L1 only; tensor L2 not claimed; L3/L4 inapplicable.
- [Validation scope](../docs/validation-b-internvl2-original-cuda-20261208.en.md).

## Previously published records

- [Qwen2.5 self-cognition default-installation CUDA record](evidence/self-cognition-qwen25-default-cuda.md)
- [Qwen2.5 self-cognition candidate CUDA record](evidence/self-cognition-qwen25-candidate-cuda.md)
- [Bounded new special token SFT record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/support/evidence/CUDA-23-new-special-tokens.md)
- [Bounded cached dataset record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/cached-dataset-runtime.md)
- [Bounded sampler index](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/support/evidence/SAMPLER-SAMPLE-cuda-bounded-20261107.json)
- [Previously published detailed validation](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.en.md)

## Current pinned B-group OpenCompass evaluation original

- [Bilingual evidence for the ARC-c official node](evidence/b-eval-llm-original-cuda-20261208.md): independent native and Jittor repair-branch runs each completed ten predictions on one RTX 4090, both with 80% accuracy; limited to the original scope.
- [Validation boundary](../docs/validation-b-eval-llm-original-cuda-20261208.en.md).

- [CUDA unit-test acceptance ledger and lessons, 2026-12-09](unit-acceptance-ledger-20261209.en.md)

## Current pinned B-group Mini-InternVL/Phi3 original L1

- [Official original CUDA L1 record](evidence/b-mini4b-phi3-original-l1-20261210.en.md) · [Validation boundary](../docs/validation-b-mini4b-phi3-l1-20261210.en.md). Independent Native and Jittor each pass the unchanged four-generation original on one RTX 4090. Numerical L2 and current default installation remain unverified; complete-node counts are unchanged.

## Current pinned B-group InternVL2.5-MPO original L1

- [Candidate official original L1](evidence/b-internvl25-mpo-original-l1-20261210.en.md) · [Validation boundary](../docs/validation-b-internvl25-mpo-l1-20261210.en.md). Both original fixed golds pass on one RTX 4090; the Job fails during post-pytest metadata collection. Native Chinese gold fails; L2 and default installation remain unaccepted, with complete-node counts unchanged.

## Group D original32768 Reward update

- [Full original export functional pass and new-artifact quality failure](evidence/d-reward-original32768-functional-quality-20261210.en.md) · [Validation scope](../docs/validation-d-reward-original32768-20261210.en.md). The original32768/256 export is restored; no additional complete-node, default-install or duplicate acceptance credit.

## Current pinned B-group classification alignment original L1 and scoped L3

- [Complete original CUDA L1](evidence/b-cls-alignment-original-l1-20261211.en.md) · [Validation boundary](../docs/validation-b-cls-alignment-l1-20261211.en.md). Four training configurations and eight inference calls complete on one RTX 4090; Native reference reused. Existing L1 is reused and original training/save/checkpoint-inference L3 now passes; L2, full acceptance and default installation remain uncertified.

Classification save-stage supplement: 255394.2 completes 112 updates and both 200-response inference calls. Composite saved/live-state checks for all four configurations accept only original training/save/checkpoint-inference L3. L2/default installation remain open and L1 is not counted again. See [updated evidence](evidence/b-cls-alignment-original-l1-20261211.en.md).

## Current pinned B-group LoRA merge saved-state revalidation

- [Official original without a training observer and saved-state component](evidence/b-lora-merge-unobserved-state-20261211.en.md) · [Validation boundary](../docs/validation-b-lora-merge-unobserved-state-20261211.en.md). `255404.1` completed the original two-step train, merge and inference on one RTX 4090, with all 336 saved optimizer counters at 2. Historical six-counter evidence is retained. Only existing L1 is revalidated and a saved-state component supplemented; no L2/L3, default-install or additional aggregate/whole-node credit.

## A146 execution queue

- [Deferred incomplete entries, recovery conditions and remaining queue](evidence/a-deferred-gpu-queue-20261211.en.md) · [machine-readable record](evidence/a-deferred-gpu-queue-20261211.json). No new acceptance or official skip.

## Group A YuFeng Guard paired L4

- [Same-allocation measurements and comparator repair](evidence/a-yufeng-paired-l4-20261211.en.md). Bounded measurements pass; Job FAILED1:0 and L2 failure remain, without whole-node acceptance.

## SDAR paired L4 on the same source version

- [Two bounded L4 results and source boundaries](evidence/a-sdar-current-paired-l4-20261211.en.md)

## SDAR first-error localization with complete gradients

- [Identical complete gradients and retained norm failure](evidence/a-sdar-full-gradient-first-error-20261211.en.md)

## Complete acceptance of two SDAR beta originals

- [Original assertions, applicable levels and same-version evidence](evidence/a-sdar-beta5-beta1-complete-20261211.en.md)

## Qwen3 first difference at block0

- [Reference reproduction and diagnostic boundaries](evidence/a-qwen3-layer-boundary-20261211.en.md)

## B group bounded original tests at the current pin

- [Host parser and ARC original-test record](evidence/b-host-arc-original-20261204.md): two B-owned nodes; the ARC original workflow passed L1 while output equivalence L2 failed.
- [English validation boundary](../docs/validation-b-host-arc-20261204.en.md) · [中文验证边界](../docs/validation-b-host-arc-20261204.md).
