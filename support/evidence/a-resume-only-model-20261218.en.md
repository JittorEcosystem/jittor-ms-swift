# Qwen2-0.5B ZeRO-3 · Single-GPU model-only resume · CUDA L1

`tests/train/test_sft.py::test_resume_only_model` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA256 `ec4842aba0f418e9329802be7f67d0ad77c49f7223d0010fd2c93ec15306ddf3`

`Qwen/Qwen2-0.5B` · `64c24a46f4b9bed1f6b918e328cd1e4554784ce7` · DeepSpeed 0.19.7 · world_size=1

Each training run uses 100 examples each from Alpaca GPT4 Chinese and English (30822d2 and 98c70d6). The original test trains for five steps, saves only the model, then loads the model and data arguments from checkpoint-5 and runs the second stage to step 10. Both runs verify local assets by hash and preserve the original test and assertions.

| Step | Host and GPU index | Runtime | JUnit seconds | JUnit SHA256 |
|---|---|---|---:|---|
| 273936.0 | cscg-qh04 · RTX 4090 × 1 (GPU 6) | PyTorch 2.11.0+cu130 / Transformers 4.48.3 | 114.795 | `8f14ef431a2852cea409224a28772b8b0c35bb9482e788fc84bcc39edd5d229b` |
| 276516.0 | cscg-qh04 · RTX 4090 × 1 (GPU 7) | [Jittor](https://github.com/King-Wood-Shen/jittor/commit/cecf217ae4cb758eccb120a3b624d90bb4e9fca4) / Transformers 4.56.2 | 1559.721 | `efb34714a7860bcb885439bd615aa6ce6230965b4ceb03bfc08ca23d41e8ee57` |

Both compute steps exited successfully with one pass each and no failures, errors or skips. All 532 candidate source hashes matched before and after execution, with zero backend fallbacks. Both runs reported the absence of a full DeepSpeed checkpoint, consistent with save_only_model and resume_only_model. The candidate used a worker thread for data prefetch.

| Step | checkpoint-5 · adapter_model SHA256 | checkpoint-10 · adapter_model SHA256 |
|---|---|---|
| 273936.0 | `1b1a656c0f386c1531e3a4d2a6d0e381ad27a0893a490bd9825ca2bdf3b79998` | `6dc1ab31e11fa1cd48a0d614b72627f79898f6be7e653afd75d8e8947eaa17ea` |
| 276516.0 | `e27b0d2e684032aaa204135356a8b8a8046be091806ac8b74dfe8cd7f0a2fb07` | `175c7c376a165ba97d0696b836e2931db02e30f421b04c4719048ebccb64cab9` |

Final second-stage losses were 1.52966442 and 1.55543518, with gradient norms of 0.46495275 and 2.08549587. Credit is limited to CUDA L1. Shard diagnostic 276443.0 is separate. Steps 276516.1 through .8 used no GPUs for monitoring and archiving. Step .5 failed to read a log before the second stage created it.

## 294286.0

Step 294286.0 ran for 791 seconds on one RTX 4090 (GPU 2, cscg-qh09). Jittor d6e84d37a used zeros for the cuDNN attention capability check. The first microbatch ended at CUDA RNG offset 768, down from 2816 in step 292811.0. This matches the next native microbatch start in 292225.0. All 168 dropout RNG ranges matched between forward and recomputation. The candidate had zero backend fallbacks. The first loss remained 0.335714 versus 0.336712 natively. Full gradients and updates remain unverified.

receipt.json SHA-256 `06abf356d668f1f45fade6eac13aa3e761d3bcf656fea6f5ce90e195daa884f6`
