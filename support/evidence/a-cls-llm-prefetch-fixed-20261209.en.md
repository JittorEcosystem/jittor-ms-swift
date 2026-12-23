# Full-update acceptance of the original Qwen2.5 classification test

This record covers only [`tests/train/test_cls.py::test_llm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_cls.py#L14) at MS-Swift 4.5.2 `ff512877`, in the recorded task-local CUDA runtime. [Machine-readable evidence](a-cls-llm-prefetch-fixed-20261209.json) retains source, observer, state and output hashes. L1/L3 are accepted; L2 and default installed dependencies remain uncertified.

The candidate uses the already published [Jittor source `20a684b2`](https://github.com/King-Wood-Shen/jittor/commit/20a684b22332f1909e89b0ac3b0a485d46274238), based on `14ddb23e` with the existing public single-worker prefetch repair `e3304d0b`. This batch adds no production runtime or math change. The original test and assertions remain unchanged; observers only read Trainer state and the actual inference call. Independent native original `239252.0` is reused.

| Check | Verified result |
|---|---|
| Original execution | `251900.0`, cscg-qh15, one RTX 4090, 8 CPUs, 64 GiB; original pytest 1 passed; Step, root and root-derived exits 0:0 |
| Complete updates | 248 updates / 990 microsteps; every one of 393 optimizer states matches each global step; training gradients enabled and prepared tensors on cuda:0 |
| Checkpoints | 50/100/150/200/248; 393 finite adapter tensors per checkpoint, saved optimizer steps match; 393 adapters change across the documented boundary |
| Original inference | 20 result rows; 20 actual CUDA inference events, model parameters and output tensors on cuda:0; fallback 0 |
| Sampled memory | 7124 MiB across 1388 whole-card samples; scheduling evidence, not a synchronized performance claim |

The original configuration remains Qwen2.5-1.5B-Instruct, JD classification #2000, LoRA, batch 2, accumulation 4, one epoch and save interval 50. All 393 adapters change from checkpoint 50 to 248. All 20 final validation prompts, labels and class predictions match the archived native results. The two independent training initializations, batches and trajectories were not matched; native Transformers 4.48.3 plans 247 updates while candidate 4.56.2 plans 248. Final class agreement is not numerical L2.

The old `246783.0` stall after step 50 remains preserved. `251823.0` completed its original call but failed the auxiliary observer assertion: PEFT BaseTuner calls the bare model's forward directly and bypasses its __call__ hook. Diagnostic `251877.0` recorded zero bare hooks versus 20 final PEFT hooks and CUDA logits, reproducing every saved output field. The successful formal retest attaches only read-only observations to the final PEFT model and actual logits decoder. Neither failed nor diagnostic execution is counted as the original-test pass.

L4 remains open: elapsed times and memory samples are not synchronized independent performance acceptance.

This result does not certify repository default pins, the complete core suite, other models, multiple workers or the full official inventory. The reused core gate previously measured 1574 passes, six failures and four skips; only manifest/layout checks were repeated afterward. Raw logs, models, complete initial-state hashes and checkpoints remain outside the repository. See the [validation page](../../docs/validation-a-cls-llm-prefetch-fixed-20261209.en.md).

## Archived adapter comparison

Native 239252.0 ended at step 247 and candidate 251900.0 at 248. Only shared saved steps appear below. Each pair had matching tensor keys and shapes and finite values. Candidate tensor hashes matched the training receipt. The error is the norm of the difference divided by the native norm. Matching step numbers do not establish shared initialization or input order. Training L2 remains open.

| Step | Different tensors | Relative error |
|---:|---:|---:|
| 50 | 393/393 | 1.414692 |
| 100 | 393/393 | 1.414779 |
| 150 | 393/393 | 1.415100 |
| 200 | 393/393 | 1.415057 |

SHA-256 (Native / Jittor)

- 50 · `e2dd005155c0d945300ff506a291d7b393169182c83a382edb3b243e539d76d2` / `553239f4b3b7613c60294b37ba38b7b76396c28312c9e2083c342f8202be14e1`
- 100 · `8565c4666dd316202d2e144ab2ea1dbb9c8f99729183f1d577a034b39d67df72` / `3c3a15ba5bb5356904d2ff063e00b3a58992dcafa13f6c6f7cee39b82e6c1d65`
- 150 · `a3ae41780b531c076a202f9f6b81ccde2ef04120ff5b4af4d9692aef6089db27` / `7d17c2b0acab9c9f3a8d3242e7239be524b66dd4e271167848f733de759be89e`
- 200 · `8f51e8795924650f528cfb7fc6a9c32e2c40bf9fcc4986dc7825b69a46d9c068` / `6b61e5a196043096aff5240f1d9c9ab6f9cd6b068346cb35122236c2855d0ba5`

## Text classification gradients on the first microbatch, 2026-12-21

Native step 283806.0 and candidate step 283870.0 each used one RTX 4090 on cscg-qh04. They exited with code 0 after 14 and 995 seconds respectively. The probe used upstream ff512877, Transformers 4.56.2 and candidate core 3018cd1f2. Both runs restored 393 initial tensors, three batch inputs and their respective random states. The candidate passed 56 math attention dispatch checks and the low-precision log probability check with zero backend fallbacks.

Scores matched exactly and both losses were 0.3390350341796875. Six sampled dropout masks matched while RNG state hashes differed. Across 393 gradients, 3,552,377 of 9,235,456 values differed. Maximum absolute error was 0.0029296875 and relative L2 error was 0.223669%. All values met the elementwise tolerance with atol and rtol set to 0.01. Zero positions matched. The probe stopped before the first update. Training L2 remains open.

Native and candidate gradient archive SHA-256 digests, respectively

- `100091737d9f4669c7ac055e4b0a1274802a2ccbf2e420c3526b8169ab8de6cc`
- `5a626bf485e2eee8be90703fb2c034704963e6ad401b99adb13a401e0e2a2c84`

## Controlled replay of the first Qwen2.5 update

Step 291711.0 used archived initial values and inputs for `tests/train/test_cls.py::test_llm` at upstream ff512877. It ran for 1,187 seconds on one RTX 4090 on cscg-qh04. The Jittor revision below enabled low-precision log probabilities in cross entropy and ordered gradient reduction. Six sampled dropout masks matched step 283806.0.

The candidate computed its own gradients and update. All four microbatch losses matched step 284002.0. Against the first gradient archive from 283806.0 and subsequent archives from 284002.0, all four accumulated gradients, the updated parameters and both AdamW moments matched exactly. Each set contained 9,235,456 values across 393 tensors. No backend fallback occurred. This covers the first update only. Full training L2 remains open.

- [Jittor fbab744b5](https://github.com/King-Wood-Shen/jittor/commit/fbab744b53352e9831034982317031de0967efe6)
- report.json SHA-256 `94c4e834f08aa991a9fc47d8f2232b33d48d96ee43db98f14b3493ecacedb8c0`
- compare1177.json SHA-256 `7faefef392ca7d7247cd99ec3621883479ad99af355e23886783c43a08471a04`

## Qwen2.5 LoRA B · 294459.0

Step 294459.0 ran for 476 seconds on one RTX 4090 (GPU 7, cscg-qh04). Jittor 05dd70023 used an isolated cuBLAS 13.1.0.3 installation with BF16 reduced-precision reduction and JITTOR_TORCH_LT_EXPANSION_DW disabled. Each layer replay used FP32 weights after update 4, archived inputs, upstream gradients and previous accumulated gradients. All 67 calls used classic cuBLAS with zero backend fallbacks. Microbatches 18 and 19 contributed 33 and 34 gate and up projection LoRA B accumulated gradients respectively. All 4,802,560 values across the 67 tensors of shape 8960 × 8 matched the native reference exactly. Continuous training and the full test remain unverified.

- report.json SHA-256 `187698aa24cf6a09d4dab212d1307afff83c8431e291149e86ec4864254b0b11`

## Qwen2.5 · 294597.0

Step 294597.0 took 1,107 seconds on one RTX 4090 (GPU 3, cscg-qh06). Jittor 05dd70023 used isolated cuBLAS 13.1.0.3 and restored the weights after update 4 and accumulated gradients after microbatch 18 from 292536.0 at random offset 16240. Both losses and all 393 accumulated gradients per microbatch matched native step 292387.0 exactly for microbatches 19 and 20 with zero backend fallbacks. The fifth optimizer update and continuous training remain unverified.

- report.json SHA-256 `611fb8c3322e0396319e2edbe39e86b9a1185c3f5fbcb6ba4fb2ef7ad55ca8b5`
