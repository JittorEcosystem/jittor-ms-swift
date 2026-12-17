# Original complete Audio and LLM AWQ CUDA exports

Both original functions at MS-Swift4.5.2 / `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` pass under the recorded private backend profiles. Independent native results are reused. Candidate Jobs, numeric Steps and original pytest calls succeed on one RTX4090 each on qh10, with fallback=0.

| Exact node | Native Step reused | Candidate Step | Original length / calibration | Layers / AWQ linears | Full saved tensors | Step duration / sampled peak |
|---|---|---|---|---|---|---|
| `tests/export/test_quant.py::test_audio_quant` | `252415.8` | `253352.2` | 8192 / 256, batch=1, FP16 | 32 / 224 | 1324 | 16m15s / 5216 MiB |
| `tests/export/test_quant.py::test_llm_quant` | `252218.0` | `253362.1` | 32768 / 256, batch=1, FP16 | 28 / 196 | 731 | 32m / 7834 MiB |

Audio retains Qwen2-Audio-7B-Instruct and ASR validation. All256 audio bytes, encoded tokens and their order match native exactly;32 layers complete704 CUDA attention and47584 CUDA pseudo-quantization calls. The original token-calibration branch makes0 audio_tower calls, granting no audio-tower numerical/generation credit. LLM retains Qwen2-7B-Instruct, identical frozen Chinese/English Alpaca files and seed/data_seed=42, completing616 CUDA attention and53396 pseudo-quantization calls over28 layers. Exact model-shard digests match across sides.

AWQ4bit/GEMM/group128/zero_point and all scale/clip searches remain intact. The original HF writer succeeds. Independent safetensors reload verifies every key, shape, dtype and tensor digest against the actual pre-save state, with finite positive scales. Only556/1324 Audio and89/731 LLM tensor hashes match across backends; remaining differences are retained. The originals call export_main only and impose no generation-quality or cross-backend numerical assertion. This adds original GPU export-function L1 only, with no numerical/quality L2. L3 is inapplicable; no original/requested L4 threshold applies. Time/memory are scheduling evidence.

Profiles use real Transformers4.51.1/AutoAWQ0.2.9, private Swift/AutoAWQ CPU staging, layerwise CUDA, inner cache disabling, calibration batch alignment and equivalent SDPA for proven purely causal masks. Audio uses a real Qwen2Audio root/AutoProcessor/language-decoder adapter and fixed real audio dependencies. The D core is38696f73 plus its recorded parent patch, reusing verified pow dtype, constructor-owned dtype and e8004ca7 storage-origin behavior. HF completeness/shared-weight checks remain. Unmodified upstream/default repository pins are not certified.

Earlier OOM, FP32 drift, missing dependencies and save failures remain failures. The pre-save LLM NAS recovery snapshot is retained. Audio's extra allocation-private snapshot is removed only after successful artifact verification and normal Job cleanup, retaining hashes and its location receipt. Large assets, logs and full tensor inventories remain outside the repository. Audio's inherited attention_calls=0 observer field is unused; authoritative per_layer_attention records32×22=704 actual calls. Raw evidence is unchanged.

[Structured evidence](d-awq-original-cuda-20261210.json) records devices, Steps, asset digests, input identities, save validation and boundaries. D covers16/20 applicable GPU scopes among25 tracked IDs. VLM, original32768 Reward frozen500, MiniMind2 and Qwen1.5 remain incomplete;5 CPU-only items are retained without reruns.
