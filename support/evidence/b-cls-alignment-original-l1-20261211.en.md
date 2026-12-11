# Group B classification alignment: complete official workflow L1

For pinned [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2), candidate `254195.2` completed [`tests/test_align/test_cls.py::test_llm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_cls.py): **1 passed, 0 failed/error/skip**, job exit 0. The independent Native original-workflow pass at `253452.0` is reused; each runtime used one RTX 4090. All four candidate training configurations advanced from 0 to 112 steps and changed their aggregate trainable-parameter hashes; all eight original inference calls returned 200 responses, with fallback=0.

These are four original configurations using three distinct model IDs:

| Order | Original model and task | Original data | Candidate training / inference |
|---|---|---|---|
| 1 | `Qwen/Qwen2.5-0.5B-Instruct`, seq_cls, 2 labels | `DAMO_NLP/jd:cls#2000` | 112 steps, aggregate parameter hash changed, 200 responses at each inference batch limits 1/16 |
| 2 | `Qwen/Qwen2.5-0.5B`, seq_cls, 2 labels | `DAMO_NLP/jd:cls#2000` | Same completion criteria |
| 3 | `AI-ModelScope/bert-base-chinese`, seq_cls, 2 labels | `DAMO_NLP/jd:cls#2000` | Same completion criteria |
| 4 | `Qwen/Qwen2.5-0.5B-Instruct`, causal_lm | `DAMO_NLP/jd#2000` | Same completion criteria |

Original per-device training/evaluation batch 4, accumulation 4, one epoch per configuration, `max_length=512`, `save_steps=100` and split ratio 0.1 are retained. Both inference variants retain load_data_args and right truncation. **The pinned function calculates and prints accuracy but asserts no fixed accuracy threshold**. This record certifies complete original-workflow execution only; printed accuracy does not establish numerical or task-quality parity.

| Item | Evidence and boundary |
|---|---|
| Original source / dependencies | Unchanged test/helper file SHA256 `d22f650f93251e3a2b05c7361f0b4a174c794967ac11600720e1345a40ca788a`. Native Torch 2.13.0+cu130; Transformers 4.56.2 on both runtimes. [Public fields](b-cls-alignment-original-l1-20261211.json) retain exact model-file hashes, before/after aggregate parameter hashes and all eight inference-file hashes |
| Product-source identity | Candidate Git tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa` is an unpublished core/compat repair snapshot including the public clip-norm API, not an installable commit. Loaded core SHA256 `c617485b5dd077fc5172dcf8fc88263999b7b768abdbd14e2555a55aa5d73e2c`. Product source changed; this record neither releases repairs nor isolates individual causality |
| Observation / runtime | Read-only `sys.setprofile` call/return observation, Trainer metadata and trainable-parameter hash snapshots were present. Observer absence is not claimed. Training/inference functions and runtime mathematics were not replaced. Exact private model/data cache resolution preserves original IDs, data and arguments |
| L2 | Unaccepted: workflow completion, 200 responses per call and changed training hashes do not replace independent cross-backend output/task-quality/numerical verification |
| L3 | L3 remains unaccepted. A restricted NumPy-only numeric reader independently verified checkpoint100/112 optimizer and scheduler values for configurations1–3: 337/337/148 states per checkpoint, all steps advanced100→112, both moments changed and remained finite, and scheduler steps and learning rates matched. Eight reader boundary checks passed and original SHA values were unchanged. Configuration4 optimizer/scheduler payloads were omitted during archival; retained hashes cannot recover their values. Its original112-step save-stage replay remains unexecuted; this update submits no new job. The Native `weights_only` protocol4 FRAME limitation proves neither payload corruption nor Torch interoperability. Cross-backend bitwise training equality is not required. |
| L4 / prior failures | The original has no explicit performance threshold, so L4 is inapplicable; timing/memory serve scheduling only. The earlier dataset-cache failure at 254028 and separate metadata-preflight failures are retained and do not count as original passes |

Only this node is added to CUDA L1, increasing 126 to 127. Whole-node acceptance, `aggregate_full` and L2/L3/L4 counts remain unchanged; default installation is not certified. Raw logs, JUnit, complete runtime receipts, retained checkpoint payloads, model/data assets and inference text remain outside the repository; configuration4 optimizer/scheduler hashes exist but their payloads are missing. [Validation summary](../../docs/validation-b-cls-alignment-l1-20261211.en.md) · [中文](b-cls-alignment-original-l1-20261211.md).
