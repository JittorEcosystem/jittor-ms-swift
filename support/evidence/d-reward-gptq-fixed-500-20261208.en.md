# Group D Reward GPTQ: fixed-artifact 500-pair quality acceptance

> Later update(2026-12-10): this page retains its historical/bounded8192 results. Original32768 export now passes, but its new-artifact frozen500 quality fails; see[the current scope](d-reward-original32768-functional-quality-20261210.en.md). No complete-node credit is added.

[中文](d-reward-gptq-fixed-500-20261208.md) · [English](d-reward-gptq-fixed-500-20261208.en.md)

Bounded L1 and the explicitly requested frozen 500-pair L2 pass for `tests/export/test_quant.py::test_reward_model` at [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py). This covers fixed private branches and the exact repaired export, without certifying current default pins. The prior artifact's failure is retained.

The unchanged official export passed 1/1 (zero failures/errors/skips) at Step `247523.0`, qh06, one RTX 4090. Fixed-artifact scoring at `248469.0`, qh04, one RTX 4090, completed 500 pairs and 1000 CUDA forwards; all 51 parameters and observed logits were cuda:0. Independent native Torch 2.11.0+cu130 reloaded the Jittor-exported artifact. Unquantized reference `241066.0` and native quantized `241892.0` scores were reused after checking all row identities and encoded-input hashes. This is Jittor quantization/export acceptance, not Jittor inference-kernel acceptance.

Reference accuracy is 0.726; native quantized and repaired Jittor-exported accuracies are both 0.716. Adaptation accuracy delta is zero, paired bootstrap 95% interval is [-0.018, 0.018], and margin Spearman is 0.9808456097. All unchanged gates pass: at most 10 additional errors in 500, interval lower bound at least -0.02, and Spearman at least 0.95. This does not claim identical scores or no quantization loss.

Frozen-input SHA-256: `2c26cd16905164b08054d031eb0abbc183b205aa8668af46fa2965af1bcf0856`. Fixed weights: 1,165,362,261 bytes, SHA-256 `818e79bce91f4323ff28ebbc9e7ea751f7593e9f367dca1b7fbd8e2c0ff4b005`. Raw candidate scores: `48a6dc6e51e4286d5bec34a2b9a8547fb258ab48375b4a05aeeab39247e67e19`. The previously validated native GPTQ v1 loader converts first packed qzero 0x77777777 on disk to 0x88888888 in memory; disk weights are unchanged.

A frozen norm-input CUDA replay (`247437.0`) showed 12 differences among 2048 elements between generic fused module-call and InternLM2's explicit forward; the latter matched native in that row. The narrow repair excludes InternLM2RMSNorm from generic fused dispatch in Python and C++, preserving its original forward. The fixed row passed at `247463.0`. This diagnostic alone neither substitutes for the complete quality test nor proves all intermediates identical.

The core base is `38696f73a830918593b75053b4a59aa160a46508` plus the [unaltered two-file patch](d-reward-internlm2-rmsnorm-20261208.patch), SHA-256 `6fdf2238fe0fa862e9fd7d61fbab21f5f36d724873b76e9dbfcc8baa3bf9c69e`. Swift private branch `4ee48ea6bf9e8417b3ddc31417f05c29121f972c` retains the earlier slow SentencePiece tokenizer, 8192-token calibration blocks, and CUDA 13 CUB compatibility conditions. These are not claimed merged into default core main. Both original weight shards, bilingual calibration, unchanged test SHA-256 `8539fdab3ec359d8c67dcd424e3799ac52ae9a3edbb4d8a8c110fac228ed2f50`, JUnit, and export hashes were checked. No original assertion, frozen pair, or quality budget was reduced.

The old accuracy 0.714 / confidence lower bound -0.024 remains a historical L2 failure. No duplicate L1 node is counted. L3 is inapplicable to this export-only test; L4 is inapplicable because no performance benchmark or claim applies. Scoring took about 54 seconds with a sampled process-tree peak of 1780 MiB (500 ms sampling can miss transients); these values are scheduling evidence only.

The [machine-readable summary](d-reward-gptq-fixed-500-20261208.json) records evidence hashes. Private full acceptance receipt SHA-256: `74525d7a91f6828b4b011fa22ef28b5b112a6a90890052968179f9c66d6fd42d`. Raw inputs, scores, logs, environment records, and JUnit remain in the private archive.
