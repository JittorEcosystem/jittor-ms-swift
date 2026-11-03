# Support records

`scope.json` owns the sole scope, with discovered upstream_features and local tooling cases. `upstream-catalog.json` lists separate model/method/Trainer/task denominators; `upstream-suites.json` selects official files. `results.json` contains actual local host results and reviewed runtime_runs only. `case.template.json` starts new scenarios.

Promotion requires complete installed Swift file hashes on both sides, matched recipe/core/compat pins, real hardware, zero fallback, every node's full successful lifecycle, independent Torch and reviewed numerical assertions. Each required node also needs node_placement[node]: actual device, positive integer tensors_observed, single_process worker_scope and the 64-character trace_sha256 of its external raw tensor-placement trace. The generic runner supplies the parent-process probe; the acceptance protocol supplies per-node traces. Distributed acceptance needs an extended per-worker protocol first.

runtime_runs maps run IDs; scope test_nodes declares required nodes and runtime_evidence.<device> selects a run. oracle_run_id binds independent reference evidence. comparison supplies kind=official_assertions, reviewed_nodes, description and finite nonnegative atol/rtol. Partial/unsupported/not_applicable statuses require limitations. New rows start unverified; deletion and provenance changes to accepted rows require explicit review.

Run `python tools/check_support.py` and `python tools/support_matrix.py`; --update generates the unique bilingual matrix without promoting status. Hardware support requires matching execution evidence.

<a id="validation-template"></a>

## Validation template

`tasks.json` supplies reviewed Chinese/English task names and their editorial order. Scope and results remain the sole evidence source. `python tools/support_matrix.py --update` regenerates both support and validation pages; CI rejects stale pages or task-name/anchor mismatches. Keep the support page concise: one unit-test row plus task rows, each device linked to a stable validation section. Validation records retain selection, results, readable execution summaries and uncovered configurations. Plans, failures and not-applicable reasons must remain visible; partial negative evidence never rejects a whole task. Acceptance criteria and reproduction belong in testing or validation, not extra support sections.

Follow the vLLM template: one unit-test row first, then official example task directories. CLI implementations belong in the tutorial navigation; registry inventories and host tooling are maintenance data. Keep the support page to its navigation and device matrix. Each device links to a stable validation section with selected configuration, result, evidence and uncovered scope. Keep bilingual task names only in `tasks.json`.

The key insertion order in `tasks.json` is the sole manual task priority: unit tests first, then core workflows, extensions, scaling and specialized tasks. Both languages and both pages follow it. Place new tasks explicitly; do not sort by name or validation status.

The training support matrix displays NVIDIA / CUDA, AMD / ROCm and Ascend. CPU testing and recorded CPU evidence remain available in validation. Examples do not require CPU-first acceptance: run the selected configuration directly on its target device against an independent native reference on matching hardware, with the required numerical and gradient comparisons and zero fallback.

Validation shows CPU rows only for recorded CPU selections, results or execution evidence; it does not add an empty CPU checklist to every task.

Each task represents a concrete workflow, such as GRPO, LoRA fine-tuning or DPO. An umbrella directory such as `examples/train` is not a task. Model, device and launcher variants share the corresponding workflow, with representative configurations selected for acceptance. Scripts in parent or device directories require explicit assignments based on their pinned commands; unclassified new scripts fail discovery. Review evidence when splitting a task; never propagate a parent claim automatically to its children.

Independent algorithms available only as flat scripts (such as CPO, KTO, MPO, ORPO and SimPO) each get a named task linking to the real file. Do not invent a directory or merge them into a parent task. Workflows with actual task directories remain grouped by directory.

Task boundaries follow concrete workflows; model, device and launcher variants stay together. `tools/task_sources.py` records complete script ownership. Review a new script’s workflow before updating this inventory and bilingual names. `tasks.json` orders core workflows, extensions, scaling, then specialist tasks and benchmarks.
