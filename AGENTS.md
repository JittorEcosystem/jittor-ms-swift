# Repository rules

- Own only this downstream library's private integration; core math and public Torch semantics belong in Jittor/compat.
- Sync and record the remote baseline before editing; preserve local work.
- Keep Chinese/English documentation paired, source guards and fixture licenses intact.
- Host fixture contracts do not establish numerical/device or full-library support.
- Use installed jittor-compat or explicit JITTOR_COMPAT_SOURCE; never infer a sibling checkout.
- Run host tests and wheel/sdist checks. Exclude real device tests unless explicitly configured.
- Keep raw logs, caches, models and artifacts outside the repository. Stage task files only.

- Explicit opt-in input compatibility may use Swift public register_template for the pinned Swift/HF recipe. Ordinary module import must not register templates or import tensor libraries. Preserve original feature extraction, frozen Swift/Core source, model math, assertions and dependency warnings; verify genuine installed provenance and matching Native/Candidate workflows. Do not register placeholder hooks or change public Torch semantics.

- Keep the fixed support template: concise matrix only, unit tests first, named task rows, per-device links to stable validation anchors. Generate paired support and validation pages together with `tools/support_matrix.py`; retain underlying scope/evidence and task names. New claims still require the existing source/device/evidence gates. Never hand-edit generated statuses.

- Follow the vLLM support template: only one unit-test row followed by official example task directories. Keep CLI implementations in tutorial navigation, not support rows. Put bilingual task names only in `support/tasks.json`. Keep the support page concise and the validation page task-first; host summaries go after task records. Preserve scope/evidence when changing presentation. Tests must reject CLI rows, missing example tasks and missing device links.

- `support/tasks.json` key insertion order is the sole manual task priority. Keep unit tests first, then core workflows, extensions, scaling and specialized tasks; render both languages and both support/validation pages in that order. Explicitly place new tasks; never alphabetize or sort by validation status.

- The training support matrix displays CUDA, ROCm and Ascend only (`SUPPORT_DEVICES`); evidence validation retains CPU plus all three accelerators (`DEVICES`). Keep CPU runners, CI and validation history. Examples do not require CPU-first acceptance: compare directly on the target hardware with the independent native backend, preserving numerical/gradient and zero-fallback checks.

- In validation task tables, render CPU only when a CPU selection, status or execution record exists; omit empty CPU placeholders while preserving recorded CPU evidence.

- A task is one concrete example workflow (for example GRPO, LoRA or DPO), not an umbrella such as `examples/train`. Keep independent child tasks separate; model, device and launcher variants may share that workflow. Assign scripts outside task directories explicitly after inspecting their pinned commands; new scripts must fail discovery until reviewed. Do not transfer a parent task's evidence to child tasks automatically.

- When independent algorithms exist only as flat scripts, give each algorithm a named task linked to its actual upstream file (`blob`); do not invent a directory or merge them into their shared parent. Keep genuine directory tasks and their model variants grouped.

- Review every official example against `tools/task_sources.py`: each script has exactly one semantic task owner. A new nested script requires explicit review, even under an existing directory. Independent algorithms/workflows stay separate; model/device/launcher variants stay together. Order core training/inference before extensions, scaling and specialist benchmarks. Preserve per-source evidence when regrouping.
