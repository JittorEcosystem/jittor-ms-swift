# Checkpoint and CUDA inference acceptance of the original two-step LoRA SFT

This record covers only [`tests/train/test_sft.py::test_lora_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py#L425) at MS-Swift 4.5.2 `ff512877`, in the recorded task-local CUDA runtime. [Machine-readable evidence](a-lora-sft-minimal-state-20261209.json) retains source, observer, state and output hashes. L1/L3 are accepted; L2 and default installed dependencies remain uncertified.

The candidate uses the already published [Jittor source `20a684b2`](https://github.com/King-Wood-Shen/jittor/commit/20a684b22332f1909e89b0ac3b0a485d46274238), based on `14ddb23e` with the existing public single-worker prefetch repair `e3304d0b`. This batch adds no production runtime or math change. The original test and assertions remain unchanged; observers only read Trainer state and the actual inference call. Independent native original `190689.89` is reused.

| Check | Verified result |
|---|---|
| Original execution | `251923.0`, cscg-qh15, one RTX 4090, 8 CPUs, 64 GiB; original pytest 1 passed; Step, root and root-derived exits 0:0 |
| Complete updates | 2 updates / 2 microsteps; every one of 336 optimizer states matches each global step; training gradients enabled and prepared tensors on cuda:0 |
| Checkpoints | 2; 336 finite adapter tensors per checkpoint, saved optimizer steps match; 336 adapters change across the documented boundary |
| Original inference | 1 result rows; 1 actual CUDA inference events, model parameters and output tensors on cuda:0; fallback 0 |
| Sampled memory | 2532 MiB across 641 whole-card samples; scheduling evidence, not a synchronized performance claim |

The original Qwen2-0.5B / Alpaca-GPT4-zh #20 recipe keeps batch 1, accumulation 1, two updates, save interval 2, split ratio 0.01 and the original InferArguments call. All 11 existing model files match the fixed ModelScope revision and cross-check against the linked HF revision in the JSON evidence; no weight download or substitute model was used. Checkpoint-2 includes adapter, optimizer, scheduler, RNG, trainer and argument files. Loading its optimizer with map_location=cuda:0 yields 672 finite CUDA moment tensors and 336 CUDA counters. All 336 adapters differ from their actually observed initial state.

The read-only Template.generate observer records the final PEFT model parameters, original input_ids/attention_mask and returned sequences on cuda:0. The original inference completes one validation sample, with 27 prompt and 292 generated tokens. The archived native original generated 12 tokens on the same validation message and label; independently trained responses differ. No matched initialization, training batch, dropout or trajectory comparison was performed, so no L2 is granted. The earlier `190689.91` training-path evidence is retained; this retest supplies the missing checkpoint bytes and inference placement.

The original has no resume or performance assertion. Resume and L4 are not invented; sampled memory and duration are scheduling evidence only.

This result does not certify repository default pins, the complete core suite, other models, multiple workers or the full official inventory. The reused core gate previously measured 1574 passes, six failures and four skips; only manifest/layout checks were repeated afterward. Raw logs, models, complete initial-state hashes and checkpoints remain outside the repository. See the [validation page](../../docs/validation-a-lora-sft-minimal-state-20261209.en.md).


This node already belongs to the historical CUDA L1 aggregate. This batch supplies the missing state and inference-placement evidence without counting the node again.
