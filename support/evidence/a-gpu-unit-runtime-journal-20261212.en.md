# Group A GPU journal and collection-scope correction

Scope remainsA146:42completeCUDA/66remaining.These diagnostics add no whole-node/L2/L4credit.Old failures/logs are retained;original assertions,comparators and tolerances are unchanged.[Machine record](a-gpu-unit-runtime-journal-20261212.json).

**The located first error is in task instrumentation.** Wrapping`model.generate`without preserving its signature hid`use_model_defaults`fromSwift,so its normal`False`was omitted.The actual pinnedTransformers4.56.2preparation function reproduces this on login:original signature→greedy;missing signature→model-default sampling/temperature0.6;functools.wraps→greedy.No model was loaded andCUDAwas not initialized.Pre-prepare`do_sample=False`did not prove effective mode.[Root cause/scope](a-generate-signature-scope-correction-20261212.json).

| Case/stage | Actual Step | GPUs | Observed result and scope |
|---|---|---|---|
| Guard original303-tokenL2 | 256940.0 | 1 |310unique parameters exactly match checkpoint;311stored tensors include tied embedding/head.103516/151936logits exceed unchanged0.01/0.01,maxabs0.375,same oldJittorarray,FAIL/21:0.This direct rawforward does not involve generate-signature changes.AcceptedL1/L4reused. |
| Qwen3 wrapped Native self-control |257115.0|1|Two independent processes match four sequences/configs/states and capture10/66/10/66vectors.Both share the signature defect;**this is not original-greedy observer fidelity**. |
| Qwen3 per-step/no-per-step controls |257115.0/257191.0|1each|SameSwift/Jinjaresponse assertion fails and four sequences match.Both lost signatures,so no production-greedy regression follows.The399parameter identity checks remain valid. |
| Small tie/cast probes |257226.0|1|All12pass,fallback0.No model argmax calls were observed,consistent with the independently proven sampling change.JobremainsFAILED/1:0;no argmax defect or official pass is claimed. |
| Corrected retest snapshot |Job257281|Requested1|Preserve original signatures;requireSwift-suppliedFalse/effectivegreedy.Reuse genuine bareNative253416.0,capture only missing full numerical data,and archive inside the fixed entry beforeCandidate.Pending acceptance. |

The soleRoPEbuffer mismatch is1/64float32CUDAvalues,1ULP/2.91e-11,within existingF32tolerance;it is not an established full-model cause.OldBF16representation hashes do not establish equality of actualFP32selection values.

Old82-token standalone replays also replaced generate signatures and addedStopAfterTarget83.Their invocation context cannot be relabeled as originalgreedy.Frozen input/RMSNorm/SiLUresults retain their actual bounded mathematical meaning and grant no originalL2.External CPU archival of~44MiBtemporaryNative references did not start before allocation expiry;no archivalStep or full persistent array set exists.Complete summaries/first-difference arrays remain.Corrected fixed entries archive immediately afterNative succeeds.

OldGuard operator observers reproduce their original rawlogits exactly.All310272first inputRMSNormvalues match independentFP64/two-stageBF16RNE;Q/K/Vprojections andQNormmatch.FirstKNormdifference is3BF16values,maxabs0.015625,relativeL2~2.38e-6.This does not grant whole-model acceptance or justify copyingNative rounding.

Source[fa1a497](https://github.com/King-Wood-Shen/jittor/commit/fa1a497cc6709e6e01aa18bab336334f645addde)retains12targetedSiLU/frozen-operator checks,whose validity does not depend on the input-generation mode.BroadCoregates are incomplete,source main is unchanged,and defaults/full-library support remain uncertified.Accepted bareNative253416.0/Jittor253434.0(Core20a)are reused within scope;defective observers establish neither new production support nor regression.
