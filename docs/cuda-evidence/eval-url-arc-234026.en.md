# Full ARC CUDA validation for online evaluation

On December 3, 2026, Slurm Step `234026.0` ran the pinned official `demo.py` on one RTX 4090. It completed in 1 hour, 17 minutes and 53 seconds with exit code `0:0`. EvalScope scored both official test subsets, and all 3,548 chat completion requests returned HTTP 200. The deployment process recorded zero backend fallbacks at startup and in the per-request audit. [Pinned official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/eval_url/demo.py)

| Subset | Samples | Accuracy |
| --- | ---: | ---: |
| ARC-Easy | 2,376 | 62.46% |
| ARC-Challenge | 1,172 | 46.33% |
| ARC | 3,548 | 57.13% |

## Runtime and validation scope

The task runner executed the original official script. Evaluation used Qwen2.5-0.5B-Instruct in BF16 with a 32,768-token context on one GPU. EvalScope 1.14.1 used the default zero-shot `test` splits and batch size 16. The model and datasets were offline copies of the original assets.

The task-local runtime used Jittor 2.0.2, vLLM 0.29.0, CUDA 13.0.88, eager mode and Triton Attention. The runner supplied the verified checkpoint RNG entrypoints, resolved Swift's `SERVICE` constant through EvalScope's existing alias, and preserved the Swift HTTP handler signature while auditing requests. These settings cover the selected official workflow. Independent native PyTorch logits parity covers two GSM8K prompts. [GSM8K workflow and numerical evidence](eval-url-gsm8k-qwen25-l2-local.en.md)

## Archived checksums

The evaluation report, request audit and complete runtime logs reside in the cluster evidence directory. Archive integrity verification passed.

| File | SHA-256 |
| --- | --- |
| `demo.py` | `24b8e2e0c345d175dd3cb480456e045be90a31dc8b2217f83df081c70af72984` |
| `demo-gate.json` | `8d151cc6981dade1a5a70219ccd3d049f5b5ad04ebc91003f851f2d7d784952c` |
| `arc.json` | `d19dea75a31f19b983c740a75d73d14f63789a7be817dd4ecab646c361c79ee9` |
| `persisted-manifest.json` | `9aba21880fd4b80cec733362b811c6c3c6ea70731dc84e5282905f0ef1478b2e` |

[中文证据](eval-url-arc-234026.md) · [Validation record](../validation.en.md#examples-eval-eval-url)
