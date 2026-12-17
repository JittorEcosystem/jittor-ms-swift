# Group B Mini-InternVL-4B (Phi3): official original L1

The pinned [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) node [`tests/test_align/test_template/test_vision.py::test_internvl2_phi3`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py#L198) completed its original pytest on Native `253541.0` and candidate `254019.4`, each with one actual RTX 4090: 1 passed, no failures/errors/skips/xfails, setup/call/teardown passed, exit 0. The candidate fallback count was zero.

The original model is `OpenGVLab/Mini-InternVL-Chat-4B-V1-5`. Both runs used BF16 and Transformers 4.46.3, retaining seed 42, max_tokens 128, temperature 0, repetition_penalty 1 and an empty system string. The default and Jinja templates each executed greeting and image generation: four calls per runtime. **This function has no response-equality or fixed-text assertion.** L1 means that this complete unchanged workflow finished without error. The original function and helpers remained byte-identical; file SHA256: `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`. Entrypoint setup only restored the original `__main__` import bindings, resolved exact private model/media fixtures and performed a read-only constructor metadata audit.

| Acceptance item | Evidence and limits |
|---|---|
| Assets | 18 files, 8,294,481,852 bytes; original weights and remote model-code file hashes are in the [public fields](b-mini4b-phi3-original-l1-20261210.json). The cat image retained the original URL bytes, SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da` |
| Actual execution | Native Torch 2.13.0+cu130; all 4,146,855,936 candidate parameters were recorded on cuda:0/BF16, with one actual GPU and zero fallback. The image workflow executed; visual coverage is not inferred from a text marker |
| Repair identity | The candidate was an unpublished core/compat repair snapshot, Git **tree** `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa`, not an installable commit. Loaded-core SHA256: `c617485b5dd077fc5172dcf8fc88263999b7b768abdbd14e2555a55aa5d73e2c` |
| Source and runtime | `production_source_changed=true`: the snapshot included RMSNorm, Linear, public FlashAttention and native-Var CPU cat-placement repairs. This record does not release those repairs or claim setup-only changes. `runtime_math_override=false`; candidate module/tensor hooks did not replace mathematics |
| L2 | Pending. All four input-ID sequences matched, lengths 6/1320/6/1319; both 21-token greetings matched exactly. Image replies first diverged at generated token 12/45. Native generated lengths were 21/104/21/128 versus candidate 21/128/21/122. Wording differences alone neither establish numerical failure nor grant cross-runtime numerical/task-quality acceptance |
| L3 / L4 | Not applicable to the original source: no training/restoration or explicit performance threshold. Timing and memory serve scheduling only |

Only this node's CUDA L1 record is added. Whole-node acceptance and `aggregate_full` counts do not increase. Default installation, this node's L2 and the full B inventory remain incomplete. Original logs, JUnit, device and loaded-core receipts, full model/media assets and earlier failures remain outside the repository. [Validation summary](../../docs/validation-b-mini4b-phi3-l1-20261210.en.md) · [中文](b-mini4b-phi3-original-l1-20261210.md).


## Full original retest after the Embedding repair

Step `254377.1` completes the same original pytest on one RTX 4090: 1 passed, no failure/error/skip, job and Step COMPLETED 0:0, fallback zero. The original model, image, requests and four input-ID sequences are retained; all 4,146,855,936 parameters remain CUDA/BF16. The approved boolean padding selection with an independent detached holder is the sole delta from tree3305, producing unpublished tree `8e831399d3b3b4f240f81723b9c08f1807b4a418` with the same C617 core. This is not an installable source release. Original test/helper/assertion bytes are unchanged, without forward/generate replacement or mathematical hooks.

Before-repair steps254306.1/254306.2 show that padding32000 incorrectly promotes the candidate output from BF16 to FP32 for the real `[32020,3072]` weights and original `[1,1320]` IDs. Reusing that Native reference, step254338.1 matches forward values, public/physical dtype and controlled repeated-index/padding gradients exactly. All12 CUDA product cases in254338.2 pass with no skips or fallback across FP32/BF16/FP16, nonfinite/signed-zero values, module negative padding and existing finite max_norm behavior. All18 original asset files (8,294,481,852 bytes) receive full SHA validation before requesting the original-test GPU.

New generated lengths are21/128/21/54; the image sequences diverge from reused Native at tokens12/16. Only L1 is revalidated. Component success and wording differences do not establish model L2; no new tolerance is invented. Original L3/L4 remain inapplicable, default installation remains uncertified, and neither the existing L1 nor complete-node count increases again. Earlier tree3305 results and failures remain retained.

## Default-configuration original revalidation on the current source (2026-12-16)

Candidate `268644.0` used one RTX 4090 on qh07 and passed the original pytest: **1 passed, zero failures/errors/skips**. Both job and numeric Step completed with exit 0:0. The default constructor gained no arguments. All four original generations across the default and jinja templates finished with the original max_tokens=128, inputs, BF16, seed and function unchanged. Generated lengths were 21/128/21/54. All 541 parameters had actual CUDA backing after inference, with zero fallback; all parameter values were not reread in this run.

The source is unpublished Git tree `56ccac15cb9a32099e079fa5abe927c60a7d8982`, based on commit `e4217614af297cb75700ba333d64e9bed0d8eaad`; loaded core SHA256 is `79fed6fe4f97edb47a7a19803abaddfe1270329b887d03d51f637e17eb935cda`. This snapshot includes CUDA Python scalar division, public FlashAttention window/causal boundaries and NVRTC loading repairs. It is not an installable commit. This evidence releases none of those public source repairs and certifies no default installation.

Reuse the 76 passed CUDA components from `268437.0`. The four missing BF16 model-head shape nodes now pass with no skips on this Step. These tests explicitly disable the external native FlashAttention entry and validate the public facade CUDA SDPA fallback boundary; they do not certify fused FA2 kernels. Prior failures and loading errors remain retained.

This supplements the existing L1 revalidation without adding unique L1 or fully accepted nodes. Complete numerical L2 remains open; L3/L4 are source-inapplicable. The sampled whole-card peak of 10,322 MiB is scheduling evidence, not allocator peak or a performance pass. See the [public fields](b-mini4b-default-revalidation-20261216.json) for JUnit, generated-ID summaries and receipt hashes. Raw logs, assets and caches remain outside the repository.


## Actual input-layout diagnostic (no new acceptance)

270550.0 qualifies five raw NPY/layout/no-alias and archive hashes for the actual layout7 forced-materialization snapshot. All five roles lack independent pre-sync raw records and their pre-sync value bits are UNKNOWN; only V/bias lacked resident storage. Fusion changed; no plain fidelity, complete-model L2 or root-cause exclusion is granted. Existing L1 is reused with level counts and denominators unchanged. See [diagnostic limits](b-mini4b-actual-layout7-diagnostic-20261216.en.md).
