# Historical tiny Qwen3 SFT workload

[中文](README.md) · [Migration guide](../../docs/legacy-migration.en.md)

`legacy-sft.json` preserves parameters and the recovery boundary recorded in the original manifest for porting. It is not executable: the two-layer synthetic model, eight-row input, runner and observer have not been imported. No repository runner reads this file automatically.

The historical protocol required per-runtime loss-window descent and correct recovery; cross-runtime floating-point differences were diagnostic. This does not establish current strict numerical acceptance, official full-size Qwen3 support or DeepSeek support.
