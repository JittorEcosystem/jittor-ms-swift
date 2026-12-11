# Qwen3-4B: readonly first-differing-layer localization

Diagnostic256229.0 for `tests/test_align/test_template/test_llm.py::test_qwen3` used oneRTX4090 on qh04. Job/numericStep are COMPLETED/0:0. Independent Native/Jittor processes run sequentially in one allocation with Swiftff512877,BF16,SDPA,DynamicCache,original warm-request order,max_tokens128 andtemperature0 preserved. The previously validated cached path stops at the agreed first-difference position for diagnosis.

## Validate the observer first

Both observed Native repeats reproduce old253483.0logits byte-for-byte, and all152boundary arrays match across repeats. Jittor reproduces old253486.0logits byte-for-byte. Prefix,generation configuration,cache class/positions match; candidate fallback0. OriginalL1 is reused from253416.0/253434.0 without replay or duplicate counting.

Native152/Jittor76arrays occupy29592576/14796288bytes. Independent audit verifies all11089920saved values are finite and exactly BF16-representable, with file hashes matching manifests. BothTF4.56.2 Qwen3 source files are byte-identical,SHA4b95c371.

## First differing boundary

| Position | Embedding | Strictly different block0elements | Maximum absolute difference | RelativeL2 |
|---|---|---:|---:|---:|
| Original37-token prefill | Identical | 40533/94720 | 0.015625 | 0.0028581405 |
| Original82-token cachedstep | Identical | 1434/2560 | 0.015625 | 0.0041694750 |

Native embeddings also match the frozen token rows read directly from the exact checkpoint; Jittor embeddings equal Native. The current first boundary lies after embedding and before block0output. Its first responsible operator is not yet identified. Strict BF16 differences alone are not a mathematical-defect finding; no intermediate threshold or L2 pass is invented.

The next stage is user-confirmed: minimal replay with only block0's11originalBF16tensors(201861632bytes) and37-token embeddings. Each backend must reproduce this full-model block output before observing Norm/QKV/Attention/MLP. Complete prerequisites before requesting GPU; no full-model load or original pass is inferred from the reduced diagnostic.

No new officialL1/L2/L4 or complete-node credit. A38accepted and70remaining are unchanged. Retain source-inapplicableL3/L4 boundaries; no default-installation/full-library certification. Job15minutes includes preparation/compilation and is for scheduling only.

[Complete layer statistics,reference gates and retained-file hashes](a-qwen3-layer-boundary-20261211.json). Raw arrays/logs remain outside the repository.
