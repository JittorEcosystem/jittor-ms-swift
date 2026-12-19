# MiniCPM-V 4.6 image description · repaired CUDA L1

`tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · [SHA-256](f-astra2-minicpmv46-image-20261219.json)

`OpenBMB/MiniCPM-V-4.6` · `9e1c1e66` · COCO val2017 `000000039769.jpg`

| Step | CUDA | JUnit (s) |
|---|---|---|
| PyTorch 2.11.0+cu130 · `250607.0` | qh13 · 1 × RTX 4090 | 16.385 |
| [Jittor](https://github.com/King-Wood-Shen/jittor/commit/47ed94595d607460bf0f3c5d0ec88ea5dec080a6) · `278688.0` | qh04 · 1 × RTX 4090 | 249.572 |

Each Step passed one test with no failures, errors or skips. The reused native test copy matched the upstream AST for the test and inference helper. The candidate ran the upstream file directly. Both used the eight verified model files and fetched the original image twice through a local proxy. Both retained the prompt, disabled thinking, generated 128 tokens and applied the original exact response equality assertion across the two template paths.

All four calls shared the same 231 input IDs. Responses and generated IDs matched within each backend. Across backends, the first 81 generated tokens matched. Token 82 was 1901 on native and 280 on the candidate. This counts scoped L1 only. Cross-backend L2 remains open.

The candidate used Transformers 5.7.0, BF16, cuBLAS 12.4.5.8, cuDNN 9.19.0.56, `CUDA_LAUNCH_BLOCKING=1` and `JT_PARA_OPT_LEVEL=4`. A private Transformers copy checked module subclasses. A separate torchvision preprocessing process with no GPU visibility performed the original uint8 bicubic resize. The Jittor model used one GPU with zero backend fallbacks and 111 Welford source cache hits.

The two paths diverged at token 88 in `278531.0`. Differences persisted with fusion disabled in `278587.0`. With an isolated cache and block-level reductions, the single-token diagnostic `278598.0` matched at all 109 checkpoints before the full assertion passed. The result covers only this configuration.
