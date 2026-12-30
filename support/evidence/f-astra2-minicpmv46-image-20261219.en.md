# MiniCPM-V 4.6 image description · repaired CUDA L1

[Latest configured L2 evidence](f-astra2-minicpmv46-l2-20261223.en.md)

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

## Full generation score comparison

Native `281061.0` and candidate `281310.0` each used one RTX 4090. The candidate used a private loader for LayerNorm and linear operations and ran the original test with zero backend fallbacks. Each side passed one test without skips. The eight model files, 231 input IDs, pixel data and attention masks matched. Both Swift and Jinja produced matching replies and all 128 generated IDs across runtimes.

Each path captured 128 × 248,094 scores. The two arrays on each side were byte-identical. Across runtimes, 16,938,117 values per path exceeded `0.01 + 0.01 × |native value|`, including 154,088 on the first step. The maximum absolute error was 1.5625. This configuration remains at L1.

Isolated replay `281432.0` checked the chunked recurrence on native first-layer inputs. With a 64-element prefix scan and four accumulators, the first-layer recurrent output and state matched exactly. This replay covered only that first-layer calculation.

NumPy SHA-256 · 281061.0 `aa08391a0f44d87d5efb7e152aa6102963e7f28c88c1967af8c40368d7c6738c` · 281310.0 `708030013aa5e69910ea0216cb13bf2d06ed4179c07cef362b3643c06bbddbb0`

## Full candidate run with chunked recurrence

Step `287324.0` reached the 15-minute limit during compilation and inference. Step `290105.0` reused the compilation cache and took 352 seconds on one RTX 4090 on qh15. The isolated candidate used FP32 convolution, a four-component RMSNorm reduction, a 64-element chunk scan and four accumulators for the triangular recurrence. The two requests made 36 calls to the chunked recurrence with zero backend fallbacks. The original assertion comparing the two template paths passed.

Both templates matched the initial inputs of `281061.0` but diverged at step 52. The native path chose 46975 and the candidate chose 1901. Over the first 52 steps with equal contexts, 5,720,409 of 12,900,888 scores per path exceeded tolerance with a maximum absolute error of 0.40625. The first step alone had 165,925 scores outside tolerance. Matching the first-layer replay did not establish full generation parity. This experiment failed L2.

NumPy SHA-256 · 290105.0 `0c5149d177b9b9533fd7b282c4f25fb6edc97e9adb9e99390df0eee9595b5ad2`

## Layer comparison for the first token

The comparison reused 109 checkpoints from native Step 281099.0 and the first score vector from 281061.0. Each Step used one RTX 4090. Step 290205.0 exited after writing its checkpoints and scores because the native file link had expired. The offline comparison used the archived original. Each row covers only the first token.

| Candidate Step | Cumulative changes in the isolated process | Differing checkpoints | Scores outside tolerance | Maximum absolute error |
| --- | --- | ---: | ---: | ---: |
| 290205.0 | Chunked recurrence | 73 | 165,925 | 0.40625 |
| 290256.0 | Gated normalization and FP32 SiLU | 67 | 129,883 | 0.34375 |
| 290324.0 | Four accumulators for query and key square sums | 64 | 135,691 | 0.25 |
| 290362.0 | Query and key normalization at width 256 | 25 | 81,945 | 0.15625 |
| 290389.0 | Stride of 32 between accumulated elements | 0 | 0 | 0 |

All 248,094 scores matched exactly in 290389.0. This comparison does not establish agreement for the remaining 127 steps.

NumPy SHA-256 · 290389.0 `279af21082fbe4648a20e0049bae71ce3d6355a3aa40b3fb51bd4a6f33445b4f`

## Full generation after first-token alignment

The isolated script in 290395.0 accepted only the prefill shape and exited at single-token decoding. After adding the decode shape check, Step 290411.0 took 58 seconds on one RTX 4090 on qh13. The original template assertion passed with 36 chunked recurrence calls and zero backend fallbacks.

Swift and Jinja each generated 128 tokens. Both matched the scores from 281061.0 exactly for the first four steps. At step five, 27,744 scores per template exceeded tolerance with a maximum absolute error of 0.125. The first token difference was at step 52, where native selected 46975 and the candidate selected 1901. Across the 52 steps with matching input contexts, 4,754,418 of 12,900,888 scores per template exceeded tolerance with a maximum absolute error of 0.5. This configuration failed L2.

NumPy SHA-256 · 290411.0 `a23877c1ec1e1311e2ed7f6c14517e494131c7b76336f4ed5d0585de777c74b1`

## Recurrent reduction during decoding

Steps 290592.0 and 290621.0 reproduced the first five score vectors of 281061.0 and 290411.0 respectively. Recurrent states differed from step two. After changing the FP32 reduction order in the isolated candidate, all 1,240,470 scores for the first five steps matched in 290642.0.

Step 290662.0 ran the official test with both templates in 57 seconds and passed its original assertion with zero backend fallbacks. Each Step above used one RTX 4090 on qh13. Both Swift and Jinja matched native scores exactly through step ten. At step 11, 73,336 scores per template exceeded tolerance. At step 82 native selected 1901 and the candidate selected 280. Of 20,343,708 scores per template over the 82 steps with matching input contexts, 6,838,317 exceeded tolerance with a maximum absolute error of 0.375. L2 remains unmet.

NumPy SHA-256 · 290662.0 `fb85cfaada070b65e46c310b772f05a3e66d26247428d0501f9acec22605bd0d`
