# CPU and Ascend integration handoff (2026-12-07)

This task branch collects input adapters, isolated dependency recipes, runtime/source mapping, asset access, subprocess lifecycle and acceptance-evidence tools with their host contracts and documentation. The public default recipe, explicitly selected private acceptance recipes and actual per-batch device evidence retain separate provenance. `full_library_support` remains `false`.

The original CPU quick teacher and math profile remains in proposal `a133ad34`. Keep machine-specific Git URLs and generated installation inputs outside the checkout. See [controlled review](ascend-source-selection.en.md) for independent source verification.

The measured host suite has 926 passes, 13 skips and five failures. These are existing public-report consistency checks: stale generated validation pages, stale official-unit count goldens, a stale public-batch-count golden and internal scheduler IDs in explanatory prose. Their public report implementations, inputs and original assertions were not rewritten by this integration; the failures remain rather than changing assertions or acceptance counts. Host checks grant no model or device qualification. The corresponding public report sources need maintainer reconciliation before merge.

At publication preparation the formal CPU/support canonical remains v572: CPU244, NPU117, four retained nonpasses and support10. New representative paired CPU BERT demo and CLI inference has an independent review; both HTTP original clients completed and their servers were shut down, with formal ledger recording handled separately. This does not qualify BERT LoRA training, unfinished GKD or the new NPU environment. The separate performance/ViT pause history is preserved; the newly requested five-algorithm profiles are a separate measurement task.

[Isolated installation and version checks](../docs/isolated-recipes.en.md)
