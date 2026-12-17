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

## Initial single-block reference gate

The confirmed replay was implemented and run as `256380.0` on qh10 with one RTX 4090. Native unobserved and observed outputs both reproduce its full-model block0 byte-for-byte, with readonly records for14submodules and all11checkpoint parameter fingerprints matching. The unobserved Jittor replay does not reproduce its own full-model reference, so it exits before submodule capture. Slurm records FAILED/13:0 after9m16s. This identifies an unresolved replay condition, not an established mathematical defect; no acceptance is added.

Static inspection shows that the compatibility frontend publishes a module on its first call; subsequent warmed calls may use native shortcuts. The original full-model reference follows a warm request. Position construction must also follow the original GenerationMixin int64 path. The next replay aligns this context, retains the strict original-reference gate and reuses the successful Native evidence. Original tests, production math and tolerances remain unchanged.

## Warmed minimal replay and first operator boundary

`256434.0` used one RTX4090 on qh10 and completed with0:0 in9m30s(job time for scheduling only). Native evidence is reused from256380.0. Jittor completes one warmup before unobserved and readonly observed runs. Both measured outputs reproduce their original256229.0full-model block0references byte-for-byte. Each backend has14submodule records; all11parameter fingerprints remain identical and candidate fallback is0. The model,37-token inputs,BF16,RoPE,SDPA and emptyDynamicCache are preserved.

Saved arrays show that the int64-position first call still equals the old first-call output byte-for-byte and fails the full-model gate; the second call reproduces the full model. The two calls differ at37882block-output elements. This resolves a first-call/warmed-dispatch replay condition; the originalFAILED13:0record remains a failure.

InputNorm,Qprojection,QNorm andKprojection agree exactly. The first equal-input/different-output module is`self_attn.k_norm`:2of37888values differ in row`[0,23,6,:]`,maxabs0.03125,relativeL2 about1.08708e-5. Subsequent Attention/MLP receive differing inputs, preventing independent attribution from their output differences. Actual position IDs,masks andcos/sin match. OneFP32inv_freq value differs by2.91e-11,but resultingBF16cos/sin agree.

| KNormposition | Native | Jittor | PosthocFP64 with explicitBF16rounding |
|---|---:|---:|---:|
| `[0,23,6,28]` | -1.7109375 | -1.71875 | -1.71875 |
| `[0,23,6,81]` | 4.21875 | 4.25 | 4.25 |

The posthocFP64calculation motivates checkingFP32reduction and rounding; it does not replace the original Native operator contract or introduce an acceptance threshold. A Native single-operator internal capture is proposed and awaits confirmation. Production math is unchanged andL2remains unaccepted. A38accepted/70remaining are unchanged.

Collection-scope correction:pinnedHFpreparation proves signature-dropping wrappers hidSwiftuse_model_defaults=Falseand restored model sampling defaults.Pre-prepareFalsewas not proof ofeffectivegreedy.Frozen input/operator findings remain bounded to actual inputs;they establish neither originalgreedyL2nor production regression.Old failures remain.See[journal/rootcause](a-gpu-unit-runtime-journal-20261212.en.md).
