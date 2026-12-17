# Original SGLang ARC CUDA acceptance

The complete original `tests/infer/test_sglang.py::test_eval` from Swift 4.5.2 / `ff512877` passed: independent PyTorch `251964.0` is reused; Jittor `252386.1` reports `1 passed`, with Job and numeric Step both `0:0`. The candidate used one RTX 4090 on qh06 (physical2, logicalcuda:0): 199 BF16 parameters and logits on CUDA, at least906 observed real worker forwards, fallback=0. Step duration31m44s and sampled process-tree peak21432MiB are scheduling evidence only.

The original Qwen/Qwen2-7B-Instruct, ARC_c/OpenCompass selection, eval_limit=None, eval_num_proc=16 and generation settings are retained. The official ARC-Challenge Dev has299 raw rows and295 after its original four-choice filter. Both sides produced295 nonempty predictions; every original prompt, gold label and row order matches. This covers the full original Dev configuration, without extending to the1172-row Test split.

Unrounded accuracy: native87.45762711864407%, candidate84.7457627118644%, delta-2.711864406779668 percentage points. The original function defines no cross-backend accuracy threshold. This difference remains explicit; acceptance is for the original GPU function, without numerical or quality-equivalence credit. Training/recovery is inapplicable; no original performance threshold is defined.

Configuration boundary: SGLang0.4.6, Transformers4.51.1, sentence-transformers2.7.0, the recorded T04 candidate core and a task-private OpenCompass. R4 explicitly loads the existing real FX bridge only at real infer/eval child entrypoints, retaining the task bodies; the inference child records fx_pytree_ready=true. Earlier R2/R3 empty-report failures remain failures. This does not certify current repository default pins or an unadapted dependency stack.

The [structured evidence](d-sglang-arc-original-cuda-20261209.json) records295-row identity, device, numeric Step, unrounded metrics and raw-artifact SHA values. Models, predictions and raw logs remain in controlled evidence storage; the private runner is not a published reproduction tool.
