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
