# Historical DeepSeek-V2-Lite recipe

[中文](README.md) · [Migration guide](../../docs/legacy-migration.en.md)

`legacy-sft-cuda.json` preserves arguments from successful job `140827`; `sft-input.jsonl` contains its original two synthetic rows. This is a historical recipe for review and porting. No runner reads this JSON, and placeholders are not expanded automatically.

| Placeholder | Explicitly supplied value |
|---|---|
| `MODEL_DIR` | Complete local model matching recorded revision and four shard hashes |
| `RECIPE_DIR` | This example directory |
| `RUN_DIR` | A new output directory outside the repository |
| `LEGACY_OBSERVER` | Reviewed and ported evidence callback; not imported yet |

Review the observer and companion sources before providing an executable entry point. Removing callback arguments does not retain original acceptance. Do not change formal pins or source guards to run the old recipe.
