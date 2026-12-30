# Seven-group official unit-test synchronization

Pinned upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. These CUDA L1 steps ran on RTX 4090 and the Jittor steps exited 0:0. Florence exercises text and image inference, the evaluation row covers the original evaluation workflow, and the five Agent rows cover their original calls and assertions. Independent numerical alignment, extended quality and performance require separate evidence.

| Group | Official pytest node | Native PyTorch step | Jittor step | GPUs per run |
|---|---|---|---|---:|
| F | `tests/test_align/test_template/test_vision.py::test_florence` | `247710.0` | `247992.0` | 1 |
| G | `tests/eval/test_eval.py::test_eval_native` | `236228.0` | `236371.0` | 1 |
| G | `tests/test_align/test_template/test_agent.py::test_qwen_zh` | `247843.0` | `247909.1` | 1 |
| G | `tests/test_align/test_template/test_agent.py::test_qwen_zh_parallel` | `248143.0` | `248426.1` | 1 |
| G | `tests/test_align/test_template/test_agent.py::test_react_en` | `249423.0` | `249480.1` | 1 |
| G | `tests/test_align/test_template/test_agent.py::test_react_zh` | `248448.0` | `248497.1` | 1 |
| G | `tests/test_align/test_template/test_agent.py::test_toolbench` | `249494.0` | `249517.1` | 1 |

## Other reviewed results

| Group | Synchronization status |
|---|---|
| A | Classification and two-step LoRA L1/L3 are published. Native replay `252190.0` confirms reference reproducibility; Jittor L2 remains open. |
| B | Shared numerical diagnostics for Transformers batch, system prompt and streaming cases failed in `252181`. Earlier original-test evidence is retained. |
| C | The original GPU scope is recorded as 33/33. The transferred two-step LoRA and minimal pretraining L2 cases require matched initial parameters, batches and dropout evidence. |
| D | Thirteen published CUDA completions are reused. Reward scoring step `252037.0` yielded an L2 confidence lower bound of −0.02005 against the unchanged −0.02 requirement. |
| E | The [acceptance ledger](../unit-acceptance-ledger-20261209.en.md) records DeepSeek R1, GKD multi-turn, two KTO cases and Liger SFT. These original records do not yet establish further Jittor CUDA credit. GKD SeqKD `251097` failed. |
| F | Janus and LLaVA-OneVision already have Jittor CUDA L1. Florence is added above. Native Step-Audio and MiniCPM records are retained. The latest Jittor MiniCPM and GOT-OCR diagnostics failed. |
| G | Published CLI and Jinja CLI originals are reused. App startup and native-only evaluation records retain their original scope; Jittor gaps remain in multimodal evaluation. |

The previously accepted ARC-c case from B now belongs to G and is counted once. Raw logs, models and internal paths are retained outside the repository.

## Group E original executions

The table lists passing original-execution receipts from group E. Runtime identity and any other applicable stages remain subject to verification. The table tracks execution scope and adds no Jittor CUDA L1 or full acceptance credit.

| Official pytest node | Original step |
|---|---|
| `tests/test_align/test_template/test_llm.py::test_deepseek_r1_distill` | `249432.0` |
| `tests/test_align/test_template/test_llm.py::test_ernie` | `248023.0` |
| `tests/test_align/test_template/test_llm.py::test_gemma3` | `247822.0` |
| `tests/test_align/test_template/test_llm.py::test_glm_edge` | `247863.0` |
| `tests/test_align/test_template/test_llm.py::test_internlm2` | `249293.0` |
| `tests/test_align/test_template/test_llm.py::test_megrez` | `249347.0` |
| `tests/test_align/test_template/test_llm.py::test_minicpm` | `247885.0` |
| `tests/test_align/test_template/test_llm.py::test_minicpm5` | `247858.0` |
| `tests/test_align/test_template/test_llm.py::test_phi4_mini` | `247748.0` |
| `tests/test_align/test_template/test_llm.py::test_yi_coder` | `247990.0` |
| `tests/test_align/test_template/test_llm.py::test_youtu_llm` | `249096.0` |
| `tests/train/test_gkd.py::test_multi_turn` | `248405.0` |
| `tests/train/test_kto.py::test_llm` | `251356.0` |
| `tests/train/test_kto.py::test_mllm` | `250949.0` |
| `tests/train/test_liger.py::test_sft` | `251037.0` |
| `tests/train/test_multilabel.py::test_reg_llm` | `248479.0` |
| `tests/train/test_multilabel.py::test_reg_mllm` | `248456.0` |
| `tests/train/test_ppo.py::test_rm` | `248799.0` |

<a id="dec10-efg"></a>

## December 10 update

Each GPU step used one RTX 4090, with one passing official pytest case for each recorded original run in the table.

| Group | Official case | Step | Accepted scope |
|---|---|---|---|
| F | `tests/test_align/test_template/test_video.py::test_qwen2_vl` | Native `253497.0`, Jittor `253552.0` | TorchCodec used matching FFmpeg libraries. After repairing Jittor's scalar repeat factor conversion, the retest retained the original video, 24-frame cap, and 128-token assertion. All required GPU stages for this original passed. |
| G | `tests/test_align/test_vllm_vlm.py::test_qwen2_vl` | `253736.0`, independent reference `253717.0` | The original vLLM invocation passed. All 754 input and 64 generated token IDs matched the reference. Earlier step `253713.0` failed the text assertion, and the cause remains open. This is an engine-level result for the passing invocation. |
| G | `tests/test_align/test_lmdeploy_vlm.py::test_qwen2_vl` | `253711.0` | The direct pipeline was closed before creating the Swift engine. Both original inference paths and the equality assertion were retained. LMDeploy selected its PyTorch engine, and the engine-level original passed. |

The G results add no Jittor CUDA credit. Group E's Llama 3.2 vLLM original at `253777.0` passed on one RTX 4090 with PyTorch 2.8, CUDA 12.8, and vLLM 0.11. Skywork `253805.0` remains a diagnostic. TeleChat2 `254055.0` stopped at tokenizer initialization due to a missing `user_token_id`.

<a id="dec11-update"></a>

## December 11 update

| Group | Official case | Steps and scope |
|---|---|---|
| B | `tests/test_align/test_template/test_vision.py::test_internvl2_phi3` | The targeted embedding checks passed in `254338.1` and `254338.2`. The repaired full-model original in `254377.0` recorded one JUnit pass. These were single-GPU jobs. This supplements existing L1 evidence. Full-model L2 remains open. |
| F | `tests/test_align/test_template/test_video.py::test_ovis2_5` | The native `254041.0` and Jittor `254419.0` originals each passed on one RTX 4090. Full acceptance covers the tested configuration. |
| F | `tests/test_align/test_template/test_vision.py::test_mineru2_5_pro` | The native `254376.0` and Jittor `254381.0` originals each passed on one RTX 4090. Full acceptance covers the tested configuration. |
| G | `tests/eval/test_eval.py::test_eval_mllm` | Jittor `254758.0` ran all 10 original RealWorldQA samples on one RTX 4090, generated 85 tokens in total, and recorded one JUnit pass with no worker exception. Native `250619.0` is reused. This update records original-function CUDA L1. |

The five Agent entries above are included in the [original-scope review](g-agent-l1-20261217.en.md).

Group E adds [Hunyuan-4B template parity](e-hunyuan4b-20261217.en.md).

Group G adds [Youtu tool-call acceptance](g-youtu-20261217.en.md).

Group G adds [Qwen/Qwen2-VL-7B-Instruct app startup](g-app-mllm-20261217.en.md).

Group G adds [Qwen/Qwen2-Audio-7B-Instruct app startup](g-app-audio-20261217.en.md).

Group E adds [01ai/Yi-6B-Chat template acceptance](e-astra2-yi6b-20261217.en.md).

Group E adds [allenai/OLMoE-1B-7B-0924-Instruct template acceptance](e-astra2-olmoe-20261217.en.md).

Group E verified the original two-template assertion for [test_megrez](e-megrez-l1-20261217.en.md) (step 275355.0).

Group E verified the original two-template assertion for [test_deepseek_prover_v2](e-prover-v2-l1-20261217.en.md) (step 275356.0).
