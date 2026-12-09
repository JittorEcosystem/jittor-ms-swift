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
