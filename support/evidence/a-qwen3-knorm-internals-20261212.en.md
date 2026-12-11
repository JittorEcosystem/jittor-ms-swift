# Qwen3: K RMSNorm original-output and rounding self-check

The38/70figures below are the A-group snapshot at diagnosis. Three separate SDAR acceptances in this batch move completeCUDAto41andremainingto67. Minimal SiLU sourcecommitfa1a497c is undergoing targeted regression in256714; it is not yet credited or pushed as a source branch.

Native single-operator diagnostic **256662.0** for `tests/test_align/test_template/test_llm.py::test_qwen3` used one RTX4090 and completed with0:0 in11seconds(scheduling only). It reuses the frozen1×37×8×128block0input and128BF16weights without loading the full model. Original HF Qwen3RMSNorm runs in Torch2.11.0+cu130/Transformers4.56.2. Two unobserved calls and one observed call reproduce Native256380.0byte-for-byte. Original tests,production math and tolerances remain unchanged.

Readonly capture preserves eight original stages:BF16-to-FP32,square,mean,epsilon addition,rsqrt,FP32normalization,BF16conversion andBF16weight multiplication. Squared values exactly match FP64squares of saved inputs rounded toFP32. The critical row's measured Native mean is`0.009227946400642395`,equal toFP64mean rounded toFP32; measured rsqrt is`10.409357070922852`.

| Position | Actual NativeFP32normalized | FP32bits | NativeBF16normalized | FinalNative | RetainedJittor |
|---|---:|---|---:|---:|---:|
| `[0,23,6,28]` | -0.869140625 | `0xbf5e8000` | -0.8671875 | -1.7109375 | -1.71875 |
| `[0,23,6,81]` | 1.73828125 | `0x3fde8000` | 1.734375 | 4.21875 | 4.25 |

BothFP32values have low16bits`0x8000`,exact BF16midpoints. Actual Native conversion follows round-to-nearest,ties-to-even. CPU emulation of the existing Jittor warp reduction gives mean`0.00922794546931982`,oneFP32ULP from measured Native. **This is not a measured Candidate intermediate** and cannot alone justify a production patch.

The authorized actual Jittor public/original/observed-kernel counterpart is submitted as256672. Its gates require reproducing the retained256434.0output before using extra mean/inverse_rms/pre-conversion records. Initial256670.0failed before runtime on a mismatched manifest filename; the failure remains and versionedv2adds an offline path guard.

This establishes Native actual arithmetic/rounding only; no new officialL1/L2/L4or complete-node credit. A38completeCUDA/70remaining unchanged. [Machine records and retained hashes](a-qwen3-knorm-internals-20261212.json),[block0reference gates](a-qwen3-layer-boundary-20261211.en.md). Raw tensors,logs and caches remain outside the repository.

## Actual Candidate kernel counterpart completed

**256672.0** used one RTX4090 on qh04 and completed0:0 in7m34s,including private-cache compilation. Public RMSNorm,original provider and the task-local observed kernel with only three extra output arrays all reproduce256434.0byte-for-byte,fallback0. BF16RNE and weight multiplication from saved actual pre-conversion values reconstruct all37888original outputs exactly.

| Actual critical-row intermediate | Native256662.0 | Jittor256672.0 |
|---|---:|---:|
| FP32mean | 0.009227946400642395 | 0.00922794546931982 |
| FP32inverse RMS | 10.409357070922852 | 10.409358024597168 |
| Pre-BF16position28 | -0.869140625 | -0.8691407442092896 |
| Pre-BF16position81 | 1.73828125 | 1.738281488418579 |

Critical mean/inverse differ by oneFP32ULP. Native pre-conversion bits end in`8000`; Candidate ends in`8002`,beyond the midpoint. Of296rows,112means and59inverses differ strictly; only two finalBF16outputs differ. This now uses measured Candidate intermediates rather than CPU emulation alone. Reduction-association/rounding differences are not automatically a mathematical defect; no production RMSNorm change is made.

## Next short diagnostic: SiLU module dispatch

Native **256686.0** on one qh04RTX4090completes0:0 in5seconds. It first reproduces the original256380.0Native SiLU output byte-for-byte,then repeats twice on actual saved256434.0Candidate SiLU input,with identical Native results. Across359936same BF16inputs,retained Candidate/Native differ at97032values,maxabs0.0078125,relativeL2 about0.0027738. Zero exceed existing model-levelatol=rtol=0.01; that display is diagnostic and grants no intermediate or official acceptance.

Public source shows existing functionalFP32opmath,but warmed C++module shortcuts apply narrow sigmoid followed by narrow multiplication,adding a rounding boundary. The minimal repair will route narrow SiLU modules to the unchanged functional owner,with CPU/CUDAcold/warm module,functional and gradient regressions. Source changes wait until the old-Core20aSDARjob finishes; this file currently records diagnosis and the repair plan only.

Boundary clarification:the rawSiLU0.01display is descriptive,not a new Qwen3full-model acceptance budget orL2grant. Fixed frozenSiLUoutputs are byte-identical. BroadCoregates in256714are incomplete;only the CUDA Coretier is retried in256786.CurrentA42/66remaining derives from separateSDARacceptance.

## Minimal SiLU fix and complete-original capture boundary

The minimal fix is published as [independent source commit fa1a497](https://github.com/King-Wood-Shen/jittor/commit/fa1a497cc6709e6e01aa18bab336334f645addde). Narrow SiLU module dispatch delegates to existing functional FP32 opmath. Six targeted CPU and six CUDA regressions pass; frozen Native SiLU outputs are exactly reproduced. Branch readback is verified; source main and default-installation certification remain unchanged.

Broad CUDA Core gate256786.0remainsFAILED/124:0:Native130passed,1failed,10skipped,2xfailed. The failing test deliberately invokes CPU-only jt.code while the launch forbids fallback,a harness-policy conflict with unchanged baseline source. The Torch session warmed up but did not complete before the overall timeout; no pass is claimed. Five prior structural failures remain.

Complete-original L2capture256904.0on one4090/qh04failed its Native old-reference gate at prefix index77. Candidate never started. Original assertions, failure and log hashes are retained. Only observer-side per-step GPU temporary allocation is being investigated; this does not establish a new production math defect or grant Qwen3L2/whole-node acceptance. Acomplete42/remaining66are unchanged.

Collection-scope correction:pinnedHFpreparation proves signature-dropping wrappers hidSwiftuse_model_defaults=Falseand restored model sampling defaults.Pre-prepareFalsewas not proof ofeffectivegreedy.Frozen input/operator findings remain bounded to actual inputs;they establish neither originalgreedyL2nor production regression.Old failures remain.See[journal/rootcause](a-gpu-unit-runtime-journal-20261212.en.md).
