# CUDA unit-test acceptance ledger · 2026-12-09

This batch records verified executions for MS-Swift 4.5.2 at upstream commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. The tests ran on RTX 4090 GPUs with the exact original node and its assertions. Rows describe the tested configuration, including candidate fixes where applicable. The repository’s [fully accepted node index](accepted-unit-nodes.json) remains the source for full acceptance counts. No extra cross-backend numerical parity, performance or default-install coverage is claimed here.

| Group | Official pytest node ID | Slurm step(s) | RTX 4090 count | Verified scope |
|---|---|---|---:|---|
| E | `tests/train/test_gkd.py::test_multi_turn` | `248405.0` | 1 | Original multi-turn GKD assertions passed. |
| E | `tests/test_align/test_template/test_llm.py::test_deepseek_r1_distill` | `249432.0` | 1 | Original assertions passed after correcting the post-thinking newline in DeepSeek R1 Jinja history. |
| E | `tests/train/test_kto.py::test_mllm` | `250949.0` | 1 | The repaired candidate passed the original training, LoRA merge, and inference assertions. |
| E | `tests/train/test_kto.py::test_llm` | `251356.0` | 1 | The original text KTO assertions passed. |
| E | `tests/train/test_liger.py::test_sft` | `251037.0` | 2 | One JUnit case passed on each of the two original DDP ranks, including checkpoint inference. |
| F | `tests/test_align/test_template/test_vision.py::test_deepseek_vl` | `251135.0 / 251364.0` | 1 + 1 | Janus 1.3B passed the original assertions on both PyTorch and Jittor. |
| F | `tests/test_align/test_template/test_vision.py::test_llava_onevision_hf` | `248096.0 / 250872.0` | 1 + 1 | LLaVA-OneVision passed the original assertions on both PyTorch and Jittor. |
| F | `tests/test_align/test_template/test_audio.py::test_step_audio2_mini` | `249415.0` | 1 | Step-Audio-2-mini passed the original assertions on native PyTorch. |
| G | `tests/app/test_app.py::test_mllm` | `250969.0` | 1 | The original UI test started, became HTTP-ready, and shut down cleanly. |
| G | `tests/eval/test_eval.py::test_eval_mllm` | `250619.0` | 1 | The original evaluation assertions passed on the native side only. |
| G | `tests/eval/test_eval.py::test_eval_url` | `250713.0` | 1 | The original URL evaluation assertions passed on the native side only. |

## What helped

- Reuse exact passing stages and isolate the first failed boundary before rerunning. For DeepSeek R1, checking the serialized conversation narrowed the fix to a newline in historical assistant messages.
- Verify assets, exact node collection and GPU placement before counting results. For Liger, use the original two-rank configuration and reconcile both JUnit results. On each inference test, keep native and Jittor evidence distinguishable.
- Preserve workflow boundaries in public records. The Gradio smoke validates launch, HTTP readiness and shutdown. Native-only evaluation receipts establish that side of the workflow. Raw logs and model files remain outside the repository.

<a id="abc-unit-acceptance"></a>

## Groups A/B/C acceptance records

| Group | Official case or batch | Verified scope |
|---|---|---|
| A | [SFT resume and template training](evidence/a-sft-originals-20261208.md), [DPO minimal](evidence/a-dpo-minimal-original-20261208.md) | Three originals already count toward CUDA L1. L3 passes within each original training, save, or resume scope. Independent numerical L2 has open items. |
| A | [InternVL2 classification prefetch repair](evidence/a-cls-mllm-prefetch-fixed-20261209.en.md) | Original `251685.0` on one RTX 4090 completes bounded L1/L3: 62 updates, all 337 states advance through 62, every adapter changes between checkpoints 50/62, five inference results, fallback zero. L2/L4, default dependencies and the complete structure gate are not certified; complete-node count is unchanged. |
| A | [Complete classification updates](evidence/a-cls-llm-prefetch-fixed-20261209.en.md), [two-step LoRA SFT](evidence/a-lora-sft-minimal-state-20261209.en.md) | Original `251900.0` and `251923.0` each pass pinned-runtime L1/L3 on one RTX 4090: 248/2 updates, 393/336 states, complete checkpoint and CUDA inference evidence, fallback zero. L2/default pins and full inventory remain open; no performance credit. |
| A | [Nemotron](evidence/unit-review-20261206.en.md#nemotron), [MiniMind2](evidence/a-minimind-existing-original-20261208.md), [SDAR beta5/beta1](evidence/a-sdar-beta5-beta1-20261208.en.md) | Nemotron CUDA L1 is already counted. MiniMind2 passes with the documented private asset resolution and registry setup. SDAR passes the two companion operator performance comparisons under the documented inputs and limits. |
| B | [ARC-c language model evaluation](../docs/validation-b-eval-llm-original-cuda-20261208.en.md), [InternVL2-2B vision template](../docs/validation-b-internvl2-original-cuda-20261208.en.md), [Qwen2.5 tool template](../docs/validation-b-qwen25-tool-original-cuda-20261208.en.md) | Each exact original passed on one GPU in independent PyTorch and Jittor runs. This update counts three new CUDA L1 nodes. |
| B | [Five multimodal processor originals](evidence/unit-review-20261206.en.md) | Original test and device records retained. Same-device CUDA comparisons are open for the two image cases, and audio and video outputs differ. |
| C | [Four top-k cases](evidence/c-topk4-cuda-20261208.en.md), [Adapter switching](evidence/c-switching-l2-bf16-cuda-20261208.en.md), [PEFT and model lookup](evidence/c-peft-state-find-cuda-20261209.en.md), [AdaLoRA, dtype and DoRA](evidence/c-peft-ada-dtype-dora-cuda-20261209.en.md) | Reuses registered CUDA originals and their applicable numerical and device evidence. Other registered batches appear in the [unit validation summary](../docs/validation.en.md#unit-tests). |

## Group D inference and quantization

[Six bounded GPU stage results](evidence/d-original-gpu-six-20261209.en.md) cover BERT GPTQ, FP8, repaired Reward GPTQ, two MLLM originals and Qwen2 streaming. New candidate Step251620.12 used one RTX4090; the other results are reused. Applicable levels follow the originals and explicitly frozen quality budgets, retaining private-configuration conditions, old failures and unmeasured numerical boundaries. Five unchanged-workload original scopes are counted as complete; bounded8192-block Reward quality does not cover default32768. Thirteen current D GPU IDs remain incomplete.

Same-day addition: [two logprobs originals](evidence/d-logprobs-original-cuda-20261209.en.md), candidate251643.4 with2passes on one RTX4090;247332.0/247338.0 reused. Returned fields are valid and fallback0, with no independent probability-parity credit. Current D original-workload scopes covered7, incomplete11; default32k Reward remains incomplete.

D full100: `tests/infer/test_infer.py::test_infer`, native247363.0 / candidate251668.3; CUDA L1 +1, D8/18 GPU scopes covered,10 remaining. [Evidence](evidence/d-plain-full100-original-cuda-20261209.en.md).

D SGLang original stream: native241827.0 / candidate251750.0; CUDA L1 +1, current D9/18GPU scopes covered,9remaining; no nonempty-content/numerical-parity claim. [Evidence](evidence/d-sglang-stream-original-cuda-20261209.en.md).

D SGLang pair: native241860.0/241859.0, candidate251808.0/.1; CUDA L1 +2, current D11/18GPU scopes covered,7remaining. [Evidence](evidence/d-sglang-pair-original-cuda-20261209.en.md).

D original NF4 export: native243388.0 / candidate251853.1; complete state restored, CUDA L1 +1, current D12/18GPU scopes covered,6remaining. [Evidence](evidence/d-vlm-nf4-original-cuda-20261209.en.md).

Original MaxMemory CUDA: native251944.0 / candidate251944.1, two visible GPUs, unchanged mapper/CLI, candidate fallback0; CUDA L1 +1. Current D13/18 GPU configurations covered,5remaining. [Evidence](evidence/d-maxmemory-original-cuda-20261209.en.md).

## Group C: final BF16 CUDA acceptance

All33 GPU-applicable nodes in the101-node C scope have completed applicable acceptance;63 host results are reused and5 official skips remain separate. Full original BF16 injection assertions and146/146 independent operands pass. Bounded source and retained failures: [BF16 CUDA L1/L2](evidence/c-bf16-injection-l2-cuda-20261209.en.md)。

D original SGLang ARC: reused Native251964.0 and candidate252386.1 on one RTX4090; all295 original Dev inputs and settings verified, fallback0, CUDA L1 +1. Accuracy87.4576%/84.7458% remains distinct; no quality-equivalence credit. Under seven-goals-20261209-r2, D has25 tracked IDs,20 GPU-applicable with14 original functional scopes covered and6 missing, plus5 CPU-only paused. [Evidence](evidence/d-sglang-arc-original-cuda-20261209.en.md).

D original complete Audio/LLM AWQ: native252415.8/252218.0 reused; candidate253352.2/253362.1 each use one RTX4090. Original8192/32768 lengths,256 calibration samples, full searches, HF serialization and1324/731 full states verified, fallback0. Original export-only CUDA L1 +2; no numerical/quality L2. D16/20 applicable GPU scopes complete,4 remain,5CPU-only paused. [Evidence](evidence/d-awq-original-cuda-20261210.en.md).

D original complete VLM AWQ: Native 252219.0 reused; candidate 253454.0 used one RTX 4090 for original length 32768, 256 samples, three blocks and all searches. All 1848 attention calls, 53396 CUDA pseudo-quantizations, 196 linears and 1122 serialized states were verified, with zero fallback. CUDA L1 export functionality +1; 644 cross-backend tensor hash differences remain, with no numerical/quality L2 credit. D has 17/20 GPU-applicable cases complete, three L2 cases continue and five CPU-only cases are not rerun. [Evidence](evidence/d-vlm-awq-original-cuda-20261210.en.md).

D Reward original32768 update: Native251902.0 and candidate253822.0 pass original functional export, one RTX4090 each. Frozen500 candidate254034.0 fails the unchanged quality CI[-0.028,0.016]. The bounded8192 pass remains separate. D full GPU acceptance stays17/20; see [evidence](evidence/d-reward-original32768-functional-quality-20261210.en.md).
