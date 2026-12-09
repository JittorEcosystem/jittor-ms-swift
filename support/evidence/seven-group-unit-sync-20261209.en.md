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
